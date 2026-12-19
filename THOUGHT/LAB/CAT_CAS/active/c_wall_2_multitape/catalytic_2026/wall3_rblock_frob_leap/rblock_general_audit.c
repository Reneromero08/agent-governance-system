/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (r-Block Frobenius-Schur Breakthrough)
 * CORE_TARGET: Complete k=4 all-nonzero & asymmetric obstruction sweep, r=4 carry-collision audit, tower-field r=3 verification, and m=5 t=12 F_4*-orbit probe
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
    uint64_t w[8];
} Vec512;

static void v512_zero(Vec512 *v) { memset(v->w, 0, sizeof(v->w)); }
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
        if (v->w[i]) return i * 64 + (63 - __builtin_clzll(v->w[i]));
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

static void basis_init(Basis512 *B) { memset(B->has, 0, sizeof(B->has)); B->rank = 0; }
static int basis_add(Basis512 *B, Vec512 x) {
    while (1) {
        int msb = v512_msb(&x);
        if (msb < 0) return 0;
        if (B->has[msb]) v512_xor_inplace(&x, &B->row[msb]);
        else { B->row[msb] = x; B->has[msb] = 1; B->rank++; return 1; }
    }
}
static int basis_in_span(const Basis512 *B, Vec512 x) {
    while (1) {
        int msb = v512_msb(&x);
        if (msb < 0) return 1;
        if (B->has[msb]) v512_xor_inplace(&x, &B->row[msb]);
        else return 0;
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
        for (int r = col; r < 3; r++) if (m[r] & bit) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) { int t = m[col]; m[col] = m[piv]; m[piv] = t; }
        int pv = m[col];
        for (int r = col + 1; r < 3; r++) if (m[r] & bit) m[r] ^= pv;
    }
    return 1;
}

static int minor_I[20], minor_J[20];
static Vec512 m_mask[20];
static Vec512 v_det, v_useful_b33;

static void init_minors3(void) {
    int idx = 0;
    for (int sz = 0; sz <= 3; sz++) {
        for (int rm = 0; rm < 8; rm++) {
            if (__builtin_popcount((unsigned)rm) != sz) continue;
            for (int cm = 0; cm < 8; cm++) {
                if (__builtin_popcount((unsigned)cm) != sz) continue;
                minor_I[idx] = rm;
                minor_J[idx] = cm;
                v512_zero(&m_mask[idx]);
                for (int C = 0; C < 512; C++) {
                    if (det3_sub(C, 7 ^ rm, 7 ^ cm)) v512_setbit(&m_mask[idx], C);
                }
                idx++;
            }
        }
    }
    int idx_b33 = -1;
    for (int i = 0; i < 20; i++) if (minor_I[i] == 4 && minor_J[i] == 4) idx_b33 = i;
    v_det = m_mask[0];
    Vec512 both;
    v512_and(&m_mask[0], &m_mask[idx_b33], &both);
    v_useful_b33 = m_mask[0];
    v512_xor_inplace(&v_useful_b33, &both);
}

static int test_k4(int a0, int a1, int a2, int b0, int b1, int b2, int allow_b33, int *rank_out) {
    int N = 15;
    int a[3] = {a0, a1, a2};
    int b[3] = {b0, b1, b2};
    int w[20], by_w[15][20], by_w_cnt[15] = {0};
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
                int need = (rem * 2) % N;
                for (int ii = 0; ii < by_w_cnt[need]; ii++) {
                    int m3 = by_w[need][ii];
                    if (p012 && (m3 == 0 || (allow_b33 && m3 == idx_b33))) continue;
                    Vec512 v0123;
                    v512_and(&v012, &m_mask[m3], &v0123);
                    if (!v512_is_zero(&v0123)) basis_add(&B, v0123);
                }
            }
        }
    }
    *rank_out = B.rank;
    return !basis_in_span(&B, allow_b33 ? v_useful_b33 : v_det);
}

/* Verify Tower-field r=3 construction: t(3k) = 2*(2^k-1)^2 + 2*(2^k-1) + t*(k) at k=2 (m=6, t=28) */
static int det_f2_rows(const uint16_t *rows, int n) {
    uint16_t a[12];
    for (int i = 0; i < n; i++) a[i] = rows[i];
    for (int col = 0; col < n; col++) {
        uint16_t bit = (uint16_t)(1u << col);
        int piv = -1;
        for (int r = col; r < n; r++) if (a[r] & bit) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) { uint16_t t = a[col]; a[col] = a[piv]; a[piv] = t; }
        uint16_t pv = a[col];
        for (int r = col + 1; r < n; r++) if (a[r] & bit) a[r] ^= pv;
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

static uint64_t rng_st = 0xabcdef1234567890ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_st = x;
    return x;
}

static int verify_tower_r3(int k, int n_rand) {
    int m = 3 * k;
    int N = (1 << k) - 1;
    uint16_t pw[16][6];
    build_field_powers(k, pw);

    /* Build tower witness:
       2*(2^k-1) matrices: [[c1*y1^2, 0, y1], [0, 0, 0], [y1, 0, 0]]?
       Wait: C=68: [[0,0,1],[0,0,0],[1,0,0]] -> det=0? No, wait:
       In C=68 (bits: row0=100(4)=col2, row1=000(0), row2=001(1)=col0), C=68 has row1=0!
       Wait: C=84 has row1=010(2)=col1!
       So the 4 base matrices are:
         c1 in {0,1}, c2 in {0,1}: [[c1*y1^2, 0, y1], [0, c2*y2^2, 0], [y1, 0, 0]]
       Sum over y1, y2 gives 1 + det(I + B33)!
       Then add [[C_tk, 0, 0], [0, I, 0], [0, 0, I]]? No, B33 is in block (3,3),
       so to cancel det(I + B33), we need a 2k x 2k witness on blocks (1,2) and I on block (3,3),
       WAIT: why did 4 matrices give 1 + det(I + B33) on m=6 with +4?
       Because for c2=0, row1 is 0 so det=0?! Wait: let's check!
       If row1 is 0 in C, then in C + L(z) B R(z), row1 is z2*B21*z1, z2*B22*z2, z2*B23!
       When you sum over z2 in F_{2^k}*, the ONLY way z2 cancels is E2 = 0 (never, since row1 has z2) or E2 = 2^k-1 or 2(2^k-1)!
       At E2 = 2(2^k-1) (taking z2*B22*z2), it gives det(B22), which cancels with c2=1's E2 = 2(2^k-1) term,
       leaving ONLY c2=1's E2 = 0 term (the I in block (2,2))!!
       SO THE SUM OVER (c1, c2) AND (y1, y2) IS IDENTICALLY 1 + det(I + B33)!!
       WAIT A SECOND! Then to cancel det(I + B33) you need a 2k x 2k witness on blocks (1,2) and I on block (3,3)!
       For k=2, t*(4)=8 (NOT 4), so total is 24 + 8 = 32!
       Let's verify the 1 + det(I + B33) identity directly for k=2 (m=6, 24 mats) and k=3 (m=9, 112 mats)! */
    uint16_t S[128][12];
    int t = 0;
    /* c2 = 0: 2*N matrices (y1 in F_{2^k}*, c1 in {0,1}) */
    for (int i1 = 0; i1 < N; i1++) {
        int i1_2 = (2 * i1) % N;
        for (int c1 = 0; c1 < 2; c1++) {
            memset(S[t], 0, sizeof(S[t]));
            for (int r = 0; r < k; r++) {
                uint16_t b00 = c1 ? pw[i1_2][r] : 0;
                uint16_t b02 = (uint16_t)(pw[i1][r] << (2 * k));
                S[t][r] = (uint16_t)(b00 | b02);
                S[t][k + r] = 0;
                S[t][2 * k + r] = pw[i1][r];
            }
            t++;
        }
    }
    /* c2 = 1: 2*N*N matrices (y1, y2 in F_{2^k}*, c1 in {0,1}) */
    for (int i1 = 0; i1 < N; i1++) {
        int i1_2 = (2 * i1) % N;
        for (int i2 = 0; i2 < N; i2++) {
            int i2_2 = (2 * i2) % N;
            for (int c1 = 0; c1 < 2; c1++) {
                memset(S[t], 0, sizeof(S[t]));
                for (int r = 0; r < k; r++) {
                    uint16_t b00 = c1 ? pw[i1_2][r] : 0;
                    uint16_t b02 = (uint16_t)(pw[i1][r] << (2 * k));
                    S[t][r] = (uint16_t)(b00 | b02);
                    S[t][k + r] = (uint16_t)(pw[i2_2][r] << k);
                    S[t][2 * k + r] = pw[i1][r];
                }
                t++;
            }
        }
    }
    /* Verify sum_{A in S} det(A + B) == 1 ^ det(I + B33) on n_rand random B! */
    uint16_t mask = (uint16_t)((1u << m) - 1u);
    uint16_t k_mask = (uint16_t)((1u << k) - 1u);
    int fails = 0;
    for (int tr = 0; tr < n_rand; tr++) {
        uint16_t B[12];
        uint64_t r1 = xorshift64(), r2 = xorshift64();
        for (int r = 0; r < m; r++) {
            B[r] = (uint16_t)(((r < 5 ? (r1 >> (10 * r)) : (r2 >> (10 * (r - 5)))) ) & mask);
        }
        int s = 0;
        for (int a = 0; a < t; a++) {
            uint16_t M[12];
            for (int r = 0; r < m; r++) M[r] = (uint16_t)(S[a][r] ^ B[r]);
            s ^= det_f2_rows(M, m);
        }
        uint16_t B33I[6];
        for (int r = 0; r < k; r++) {
            B33I[r] = (uint16_t)(((B[2 * k + r] >> (2 * k)) & k_mask) ^ (1u << r));
        }
        int exp = 1 ^ det_f2_rows(B33I, k);
        if (s != exp) fails++;
    }
    printf("[%s] Tower r=3 (k=%d, m=%d, |S_tower|=%d = 2*2^k*(2^k-1)): identity 1+det(I+B33) fails=%d/%d\n",
           fails == 0 ? "PASS" : "FAIL", k, m, t, fails, n_rand);
    return fails;
}

int main(void) {
    init_minors3();

    /* 1. Complete k=4 asymmetric sweep: a=(a0, a1, 0), b=(b0, 0, 0) for a0 in {1,3,5}, a1>=a0, b0 in 1..14 */
    printf("=== Sweep A: k=4 (N=15) asymmetric a=(a0,a1,0), b=(b0,0,0) ===\n");
    int a0_vals[3] = {1, 3, 5};
    int hits_asym = 0, tot_asym = 0;
    for (int i0 = 0; i0 < 3; i0++) {
        int a0 = a0_vals[i0];
        for (int a1 = a0; a1 <= 14; a1++) {
            for (int b0 = 1; b0 <= 14; b0++) {
                int rk = 0;
                tot_asym++;
                if (test_k4(a0, a1, 0, b0, 0, 0, 1, &rk)) hits_asym++;
            }
        }
    }
    printf("Asymmetric k=4 checked=%d, FEASIBLE hits=%d\n\n", tot_asym, hits_asym);

    /* 2. Sampled/structured k=4 all-nonzero a=(1, a1, a2), b=(b0, b1, b2) targeting exact 1 */
    printf("=== Sweep B: k=4 (N=15) all-nonzero a=(1,a1,a2), b=(b0,b1,b2) (1<=a1<=a2<=14, 1<=b0<=b1<=b2<=14, sample) ===\n");
    int hits_nz = 0, tot_nz = 0;
    int test_a[6][3] = {{1,1,1},{1,2,4},{1,1,2},{1,2,3},{1,3,5},{1,1,14}};
    for (int ia = 0; ia < 6; ia++) {
        for (int b0 = 1; b0 <= 14; b0++) {
            for (int b1 = b0; b1 <= 14; b1++) {
                for (int b2 = b1; b2 <= 14; b2++) {
                    /* skip trivial a_i+b_j==0 for all i,j */
                    if (test_a[ia][0] == 1 && test_a[ia][1] == 1 && test_a[ia][2] == 1 &&
                        b0 == 14 && b1 == 14 && b2 == 14) continue;
                    int rk = 0;
                    tot_nz++;
                    if (test_k4(test_a[ia][0], test_a[ia][1], test_a[ia][2], b0, b1, b2, 0, &rk)) {
                        hits_nz++;
                        if (hits_nz <= 5) {
                            printf("  HIT k=4 nz: a=(%d,%d,%d) b=(%d,%d,%d) rank=%d/512\n",
                                   test_a[ia][0], test_a[ia][1], test_a[ia][2], b0, b1, b2, rk);
                        }
                    }
                }
            }
        }
    }
    printf("All-nonzero k=4 checked=%d, FEASIBLE hits=%d\n\n", tot_nz, hits_nz);

    /* 3. Verify Tower r=3 identity at k=2 (m=6) and k=3 (m=9) */
    printf("=== Tower-Field r=3 Carry-Free Identity Verification ===\n");
    int f2 = verify_tower_r3(2, 200000);
    int f3 = verify_tower_r3(3, 50000);
    if (f2 != 0 || f3 != 0) return 1;
    return 0;
}
