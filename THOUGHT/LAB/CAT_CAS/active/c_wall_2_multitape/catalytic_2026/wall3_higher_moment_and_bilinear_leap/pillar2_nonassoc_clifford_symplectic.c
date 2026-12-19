/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Higher-Moment Farkas Tower & Non-Associative/Bilinear Leap)
 * CORE_TARGET: Pillar 2 -- Non-Associative (Zorn Split Octonions, Cayley-Dickson, Twisted Loops), Clifford-Algebra / Spinor Representations (Cl_2, Cl_3, Spinor Cl_6), Exterior-Power Lambda^2(M_4), F_4-Hermitian Reduced-Norm Families, and Alternating / Symplectic Sp_{2k}(F_2) Congruence-Orbit Escape Audit at m = 4, 6, 8
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

/* ---------------- Generic Small-m (m <= 8) Matrix & Minor Engine ---------------- */

static int popcnt8(uint32_t x) {
    int c = 0;
    while (x) { x &= x - 1u; c++; }
    return c;
}

/* Precomputed subset tables for m = 4, 6, 8 */
typedef struct {
    int m;
    int K;                  /* C(2m, m) */
    int nwords;             /* (K + 63) / 64 */
    int nsub[9];            /* C(m, r) */
    uint8_t subs[9][70];    /* subsets of size r */
    int sub_idx[256];       /* index within size class */
    int minor_off[9];       /* starting bit offset for size r (r=m is at offset 0!) */
} MinorTable;

static void init_minor_table(MinorTable *mt, int m) {
    memset(mt, 0, sizeof(*mt));
    mt->m = m;
    for (int mask = 0; mask < (1 << m); mask++) {
        int r = popcnt8((uint32_t)mask);
        mt->sub_idx[mask] = mt->nsub[r];
        mt->subs[r][mt->nsub[r]++] = (uint8_t)mask;
    }
    /* Put r = m (full determinant) at bit 0 so e_0 = bit 0! */
    int off = 0;
    mt->minor_off[m] = off;
    off += mt->nsub[m] * mt->nsub[m]; /* 1 */
    for (int r = 0; r < m; r++) {
        mt->minor_off[r] = off;
        off += mt->nsub[r] * mt->nsub[r];
    }
    mt->K = off;
    mt->nwords = (off + 63) / 64;
}

/* Compute all K = C(2m, m) minors of an m x m F_2 matrix (rows[0..m-1]) via Laplace DP.
 * Bit 0 = det(A) (the constant term of det(X + A)). */
static void compute_minor_vec(const MinorTable *mt, const uint8_t *rows, uint64_t *vec) {
    int m = mt->m;
    memset(vec, 0, (size_t)mt->nwords * sizeof(uint64_t));

    /* dp[r] holds det(A_{I, J}) for |I| = |J| = r, indexed by i_idx * nsub[r] + j_idx.
     * Max nsub[r] for m <= 8 is C(8, 4) = 70, so 70*70 = 4900 bytes per level. */
    static uint8_t dp_prev[4900];
    static uint8_t dp_curr[4900];

    /* r = 0: empty minor = 1 */
    dp_prev[0] = 1;
    int bit0 = mt->minor_off[0];
    vec[bit0 >> 6] |= (1ULL << (bit0 & 63));

    for (int r = 1; r <= m; r++) {
        int nr = mt->nsub[r];
        int np = mt->nsub[r - 1];
        int base = mt->minor_off[r];
        for (int ii = 0; ii < nr; ii++) {
            uint8_t rmask = mt->subs[r][ii];
            /* Lowest set bit = first row in I */
            int r0 = 0;
            while (!((rmask >> r0) & 1u)) r0++;
            uint8_t rrest = (uint8_t)(rmask ^ (1u << r0));
            int rrest_idx = mt->sub_idx[rrest];
            uint8_t row_bits = rows[r0];
            const uint8_t *prev_row = &dp_prev[rrest_idx * np];

            for (int jj = 0; jj < nr; jj++) {
                uint8_t cmask = mt->subs[r][jj];
                uint8_t active = (uint8_t)(cmask & row_bits);
                uint8_t parity = 0;
                while (active) {
                    int c = __builtin_ctz((unsigned)active);
                    active &= (uint8_t)(active - 1u);
                    int crest_idx = mt->sub_idx[cmask ^ (1u << c)];
                    parity ^= prev_row[crest_idx];
                }
                dp_curr[ii * nr + jj] = parity;
                if (parity) {
                    int bit = base + ii * nr + jj;
                    vec[bit >> 6] |= (1ULL << (bit & 63));
                }
            }
        }
        memcpy(dp_prev, dp_curr, (size_t)(nr * nr));
    }
}

/* Incremental F_2 linear basis over K <= 12870 bits */
typedef struct {
    int K;
    int nwords;
    int rank;
    int *piv_bit;
    uint64_t *basis; /* basis[i * nwords .. (i+1)*nwords - 1] */
    int max_rank;
} F2Basis;

static void f2basis_init(F2Basis *b, int K, int max_rank) {
    b->K = K;
    b->nwords = (K + 63) / 64;
    b->rank = 0;
    b->max_rank = max_rank;
    b->piv_bit = (int *)malloc((size_t)max_rank * sizeof(int));
    b->basis = (uint64_t *)calloc((size_t)max_rank * (size_t)b->nwords, sizeof(uint64_t));
    if (!b->piv_bit || !b->basis) { fprintf(stderr, "OOM\n"); exit(1); }
}

static void f2basis_free(F2Basis *b) {
    free(b->piv_bit);
    free(b->basis);
}

static int f2basis_insert(F2Basis *b, uint64_t *v) {
    int nw = b->nwords;
    for (int i = 0; i < b->rank; i++) {
        int pb = b->piv_bit[i];
        if ((v[pb >> 6] >> (pb & 63)) & 1ULL) {
            const uint64_t *bi = &b->basis[(size_t)i * (size_t)nw];
            for (int w = 0; w < nw; w++) v[w] ^= bi[w];
        }
    }
    int first = -1;
    for (int w = 0; w < nw; w++) {
        if (v[w]) {
            first = (w << 6) + __builtin_ctzll(v[w]);
            break;
        }
    }
    if (first < 0) return 0;
    if (b->rank < b->max_rank) {
        b->piv_bit[b->rank] = first;
        memcpy(&b->basis[(size_t)b->rank * (size_t)nw], v, (size_t)nw * sizeof(uint64_t));
        b->rank++;
    }
    return 1;
}

/* Check if e_0 (bit 0 = 1, all others = 0) lies in span of basis */
static int f2basis_contains_e0(const F2Basis *b) {
    int nw = b->nwords;
    uint64_t *v = (uint64_t *)calloc((size_t)nw, sizeof(uint64_t));
    if (!v) { fprintf(stderr, "OOM\n"); exit(1); }
    v[0] = 1ULL;
    for (int i = 0; i < b->rank; i++) {
        int pb = b->piv_bit[i];
        if ((v[pb >> 6] >> (pb & 63)) & 1ULL) {
            const uint64_t *bi = &b->basis[(size_t)i * (size_t)nw];
            for (int w = 0; w < nw; w++) v[w] ^= bi[w];
        }
    }
    int zero = 1;
    for (int w = 0; w < nw; w++) if (v[w]) { zero = 0; break; }
    free(v);
    return zero;
}

/* Matrix multiplication and congruence helpers for m <= 8 */
static void mat_mul(int m, const uint8_t *A, const uint8_t *B, uint8_t *C) {
    for (int r = 0; r < m; r++) {
        uint8_t ar = A[r], out = 0;
        for (int k = 0; k < m; k++) if ((ar >> k) & 1u) out ^= B[k];
        C[r] = out;
    }
}

static void mat_trans(int m, const uint8_t *A, uint8_t *AT) {
    for (int r = 0; r < m; r++) AT[r] = 0;
    for (int r = 0; r < m; r++) {
        for (int c = 0; c < m; c++) {
            if ((A[r] >> c) & 1u) AT[c] |= (uint8_t)(1u << r);
        }
    }
}

static void mat_congruence(int m, const uint8_t *P, const uint8_t *A, uint8_t *out) {
    uint8_t tmp[8], PT[8];
    mat_mul(m, P, A, tmp);
    mat_trans(m, P, PT);
    mat_mul(m, tmp, PT, out);
}

static int mat_eq(int m, const uint8_t *A, const uint8_t *B) {
    for (int r = 0; r < m; r++) if (A[r] != B[r]) return 0;
    return 1;
}

/* ---------------- Part 2A: Non-Associative / Clifford / Exterior / Hermitian Builders ---------------- */

/* Build left-multiplication matrix L_x in M_n(F_2) given structure constants mult[i][j] = mask of e_i * e_j */
static void build_left_mul_mat(int n, const uint8_t mult[8][8], uint8_t x, uint8_t *L) {
    /* (L_x * e_j) = sum_i x_i * (e_i * e_j), so column j of L_x is sum_{i: x_i=1} mult[i][j] */
    for (int r = 0; r < n; r++) L[r] = 0;
    for (int j = 0; j < n; j++) {
        uint8_t col = 0;
        for (int i = 0; i < n; i++) {
            if ((x >> i) & 1u) col ^= mult[i][j];
        }
        for (int r = 0; r < n; r++) {
            if ((col >> r) & 1u) L[r] |= (uint8_t)(1u << j);
        }
    }
}

/* Clifford algebra Cl(F_2^d, Q) for d = 2 (m=4) or d = 3 (m=8).
 * Basis indexed by subset mask s in 0..(2^d - 1).
 * Q(v) = sum_i q_diag[i] v_i + sum_{i<j} q_bilin[i][j] v_i v_j. */
static void init_clifford_table(int d, const uint8_t q_diag[3], const uint8_t q_bilin[3][3],
                                uint8_t mult[8][8]) {
    int n = 1 << d;
    memset(mult, 0, 64);
    /* First compute e_k * e_mask recursively by pushing generator k across mask */
    uint8_t gen_mul[3][8];
    memset(gen_mul, 0, sizeof(gen_mul));
    for (int k = 0; k < d; k++) {
        for (int s = 0; s < n; s++) {
            /* Compute e_k * e_s: push e_k past bits i < k using e_k e_i = e_i e_k + B(k,i) */
            /* Represent element as bitmask over 2^d basis elements */
            uint8_t res = 0;
            /* Collect bits of s in increasing order */
            int bits[3], nb = 0;
            for (int i = 0; i < d; i++) if ((s >> i) & 1) bits[nb++] = i;
            /* Recursive push of e_k across bits[pos..nb-1] */
            /* Since d <= 3, do explicit loop over swap choices */
            uint8_t cur_masks[8];
            int cur_pos[8];
            int nc = 1;
            cur_masks[0] = 0; /* prefix already passed */
            cur_pos[0] = 0;
            while (nc > 0) {
                uint8_t pref = cur_masks[--nc];
                int pos = cur_pos[nc];
                if (pos == nb) {
                    res ^= (uint8_t)(1u << (pref | (1u << k)));
                    continue;
                }
                int bi = bits[pos];
                if (k < bi) {
                    /* Insert k here! Remaining bits are > k */
                    uint8_t tail = 0;
                    for (int t = pos; t < nb; t++) tail |= (uint8_t)(1u << bits[t]);
                    res ^= (uint8_t)(1u << (pref | (1u << k) | tail));
                } else if (k == bi) {
                    /* e_k * e_k = Q(e_k) */
                    if (q_diag[k]) {
                        uint8_t tail = 0;
                        for (int t = pos + 1; t < nb; t++) tail |= (uint8_t)(1u << bits[t]);
                        res ^= (uint8_t)(1u << (pref | tail));
                    }
                } else {
                    /* k > bi: e_k * e_{bi} = e_{bi} * e_k + B(bi, k) */
                    /* Term 1: pass e_{bi} */
                    cur_masks[nc] = (uint8_t)(pref | (1u << bi));
                    cur_pos[nc] = pos + 1;
                    nc++;
                    /* Term 2: commutator B(bi, k) kills both e_k and e_{bi} */
                    if (q_bilin[bi][k]) {
                        uint8_t tail = 0;
                        for (int t = pos + 1; t < nb; t++) tail |= (uint8_t)(1u << bits[t]);
                        res ^= (uint8_t)(1u << (pref | tail));
                    }
                }
            }
            gen_mul[k][s] = res;
        }
    }
    /* Now fill mult[a][b] by induction on popcount(a) */
    for (int b = 0; b < n; b++) mult[0][b] = (uint8_t)(1u << b);
    for (int a = 1; a < n; a++) {
        /* Lowest bit k in a: e_a = e_k * e_{a ^ (1<<k)} */
        int k = __builtin_ctz((unsigned)a);
        int rest = a ^ (1 << k);
        for (int b = 0; b < n; b++) {
            uint8_t mid = mult[rest][b];
            uint8_t out = 0;
            for (int s = 0; s < n; s++) {
                if ((mid >> s) & 1u) out ^= gen_mul[k][s];
            }
            mult[a][b] = out;
        }
    }
}

/* Zorn vector-matrix split octonion algebra O_s(F_2):
 * Bits: 0=a, 1=u0, 2=u1, 3=u2, 4=v0, 5=v1, 6=v2, 7=d.
 * Norm N(x) = a*d + u.v (non-degenerate quadratic form of Arf invariant 0). */
static uint8_t zorn_mul_elem(uint8_t x, uint8_t y) {
    uint8_t a = x & 1u, u0 = (x >> 1) & 1u, u1 = (x >> 2) & 1u, u2 = (x >> 3) & 1u;
    uint8_t v0 = (x >> 4) & 1u, v1 = (x >> 5) & 1u, v2 = (x >> 6) & 1u, d = (x >> 7) & 1u;
    uint8_t a2 = y & 1u, u20 = (y >> 1) & 1u, u21 = (y >> 2) & 1u, u22 = (y >> 3) & 1u;
    uint8_t v20 = (y >> 4) & 1u, v21 = (y >> 5) & 1u, v22 = (y >> 6) & 1u, d2 = (y >> 7) & 1u;

    uint8_t oa = (uint8_t)((a & a2) ^ (u0 & v20) ^ (u1 & v21) ^ (u2 & v22));
    uint8_t od = (uint8_t)((v0 & u20) ^ (v1 & u21) ^ (v2 & u22) ^ (d & d2));
    /* u_out = a*u' + d'*u + (v x v') */
    uint8_t ou0 = (uint8_t)((a & u20) ^ (d2 & u0) ^ (v1 & v22) ^ (v2 & v21));
    uint8_t ou1 = (uint8_t)((a & u21) ^ (d2 & u1) ^ (v2 & v20) ^ (v0 & v22));
    uint8_t ou2 = (uint8_t)((a & u22) ^ (d2 & u2) ^ (v0 & v21) ^ (v1 & v20));
    /* v_out = a'*v + d*v' + (u x u') */
    uint8_t ov0 = (uint8_t)((a2 & v0) ^ (d & v20) ^ (u1 & u22) ^ (u2 & u21));
    uint8_t ov1 = (uint8_t)((a2 & v1) ^ (d & v21) ^ (u2 & u20) ^ (u0 & u22));
    uint8_t ov2 = (uint8_t)((a2 & v2) ^ (d & v22) ^ (u0 & u21) ^ (u1 & u20));

    return (uint8_t)(oa | (ou0 << 1) | (ou1 << 2) | (ou2 << 3)
                     | (ov0 << 4) | (ov1 << 5) | (ov2 << 6) | (od << 7));
}

static void init_zorn_table(uint8_t mult[8][8]) {
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            mult[i][j] = zorn_mul_elem((uint8_t)(1u << i), (uint8_t)(1u << j));
        }
    }
}

/* Standard Cayley-Dickson octonion multiplication mod 2 (Fano plane triples, e_i^2 = 1 for all i) */
static void init_cayley_dickson_mod2(uint8_t mult[8][8]) {
    memset(mult, 0, 64);
    for (int i = 0; i < 8; i++) {
        mult[0][i] = (uint8_t)(1u << i);
        mult[i][0] = (uint8_t)(1u << i);
        if (i > 0) mult[i][i] = 1u; /* e_i^2 = 1 mod 2 */
    }
    /* Fano lines: (1,2,4), (2,3,5), (3,4,6), (4,5,7), (5,6,1), (6,7,2), (7,1,3) */
    const int fano[7][3] = {
        {1, 2, 4}, {2, 3, 5}, {3, 4, 6}, {4, 5, 7}, {5, 6, 1}, {6, 7, 2}, {7, 1, 3}
    };
    for (int f = 0; f < 7; f++) {
        int a = fano[f][0], b = fano[f][1], c = fano[f][2];
        mult[a][b] = mult[b][a] = (uint8_t)(1u << c);
        mult[b][c] = mult[c][b] = (uint8_t)(1u << a);
        mult[c][a] = mult[a][c] = (uint8_t)(1u << b);
    }
}

/* Build 8x8 Spinor representation of Cl(F_2^6, Q_0) via 3 tensor copies of Pauli/Cl_2:
 * Gamma_0..5 satisfy Gamma_i^2 = 0 (or I), Gamma_i Gamma_j + Gamma_j Gamma_i = B(i,j) I_8.
 * Specifically: use hyperbolic pairs (p_a, q_a) for a=0,1,2 with p_a^2 = q_a^2 = 0, p_a q_a + q_a p_a = I. */
static void build_spinor_cl6_gammas(uint8_t G[6][8]) {
    /* On 3-bit basis |b2 b1 b0>:
     * For a = 0,1,2:
     *   p_a |b> = (bit a == 0) ? |b ^ (1<<a)> : 0
     *   q_a |b> = (bit a == 1) ? |b ^ (1<<a)> : 0
     * Over F_2, signs don't matter! Wait: p_a and q_b for a != b COMMUTE over F_2 (since -1 = +1)!
     * Wait: in char 2, e_i e_j + e_j e_i = B(i,j) means orthogonal vectors COMMUTE!
     * And p_a q_a + q_a p_a = I_8, p_a^2 = 0, q_a^2 = 0!
     * Check: (sum (u_a p_a + v_a q_a))^2 = (sum u_a v_a) * I_8 = Q_0(u, v) * I_8!! EXACT! */
    memset(G, 0, 48);
    for (int a = 0; a < 3; a++) {
        for (int b = 0; b < 8; b++) {
            int nb = b ^ (1 << a);
            if (((b >> a) & 1) == 0) {
                G[2 * a][nb] |= (uint8_t)(1u << b);     /* p_a */
            } else {
                G[2 * a + 1][nb] |= (uint8_t)(1u << b); /* q_a */
            }
        }
    }
}

/* Exterior square Lambda^2(A) in M_6(F_2) for A in M_4(F_2).
 * 2-subsets of {0,1,2,3}: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3). */
static void build_ext2_m6(const uint8_t A4[4], uint8_t L6[6]) {
    static const int pairs[6][2] = {{0,1}, {0,2}, {0,3}, {1,2}, {1,3}, {2,3}};
    for (int r = 0; r < 6; r++) {
        int r0 = pairs[r][0], r1 = pairs[r][1];
        uint8_t row = 0;
        for (int c = 0; c < 6; c++) {
            int c0 = pairs[c][0], c1 = pairs[c][1];
            int d = (((A4[r0] >> c0) & 1) & ((A4[r1] >> c1) & 1))
                  ^ (((A4[r0] >> c1) & 1) & ((A4[r1] >> c0) & 1));
            if (d) row |= (uint8_t)(1u << c);
        }
        L6[r] = row;
    }
}

/* Embed k x k F_4-Hermitian matrix into M_{2k}(F_2) (k = 2 -> m=4, k = 3 -> m=6, k = 4 -> m=8).
 * F_4 = {0, 1, w, w^2} with w = [[0,1],[1,1]], conjugate(w) = w^2 = [[1,1],[1,0]].
 * Diagonal entries in F_2 (0 or I_2); off-diagonal (i,j) in F_4, (j,i) = conj(entry). */
static void build_hermitian_f4(int k, uint32_t code, uint8_t *M) {
    int m = 2 * k;
    for (int r = 0; r < m; r++) M[r] = 0;
    /* 2x2 F_4 blocks: 0->0, 1->I2, 2->w=[[0,1],[1,1]], 3->w^2=[[1,1],[1,0]] */
    static const uint8_t blk[4][2] = {{0, 0}, {1, 2}, {2, 3}, {3, 1}};
    static const int conj_idx[4] = {0, 1, 3, 2};
    int bitpos = 0;
    for (int i = 0; i < k; i++) {
        int d = (code >> bitpos) & 1u;
        bitpos += 1;
        if (d) {
            M[2 * i] |= (uint8_t)(1u << (2 * i));
            M[2 * i + 1] |= (uint8_t)(1u << (2 * i + 1));
        }
    }
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            int e = (code >> bitpos) & 3u;
            bitpos += 2;
            int ec = conj_idx[e];
            M[2 * i] |= (uint8_t)(blk[e][0] << (2 * j));
            M[2 * i + 1] |= (uint8_t)(blk[e][1] << (2 * j));
            M[2 * j] |= (uint8_t)(blk[ec][0] << (2 * i));
            M[2 * j + 1] |= (uint8_t)(blk[ec][1] << (2 * i));
        }
    }
}

/* Alternating matrix in Alt_m(F_2) from upper-triangular bitmask (m*(m-1)/2 bits) */
static void build_alt_mat(int m, uint32_t mask, uint8_t *A) {
    for (int r = 0; r < m; r++) A[r] = 0;
    int bit = 0;
    for (int r = 0; r < m; r++) {
        for (int c = r + 1; c < m; c++) {
            if ((mask >> bit) & 1u) {
                A[r] |= (uint8_t)(1u << c);
                A[c] |= (uint8_t)(1u << r);
            }
            bit++;
        }
    }
}

/* Symplectic Hamiltonian matrix A in M_{2k}(F_2): J*A is symmetric, where J = [[0, I_k], [I_k, 0]].
 * Equivalently A = [[B, C], [D, B^T]] with C, D symmetric (k*(k+1)/2 bits each) and B arbitrary (k^2 bits). */
static void build_sp_ham_mat(int k, uint64_t code, uint8_t *A) {
    int m = 2 * k;
    for (int r = 0; r < m; r++) A[r] = 0;
    int bit = 0;
    /* B (k x k) and B^T */
    for (int r = 0; r < k; r++) {
        for (int c = 0; c < k; c++) {
            if ((code >> bit) & 1ULL) {
                A[r] |= (uint8_t)(1u << c);
                A[k + c] |= (uint8_t)(1u << (k + r));
            }
            bit++;
        }
    }
    /* C symmetric (top-right) */
    for (int r = 0; r < k; r++) {
        for (int c = r; c < k; c++) {
            if ((code >> bit) & 1ULL) {
                A[r] |= (uint8_t)(1u << (k + c));
                A[c] |= (uint8_t)(1u << (k + r));
            }
            bit++;
        }
    }
    /* D symmetric (bottom-left) */
    for (int r = 0; r < k; r++) {
        for (int c = r; c < k; c++) {
            if ((code >> bit) & 1ULL) {
                A[k + r] |= (uint8_t)(1u << c);
                A[k + c] |= (uint8_t)(1u << r);
            }
            bit++;
        }
    }
}

/* Companion matrix of polynomial x^d + ... over F_2 (poly_low has bits 0..d-1) */
static void build_companion(int d, uint8_t poly_low, uint8_t *C) {
    for (int r = 0; r < d; r++) C[r] = 0;
    for (int r = 0; r < d - 1; r++) C[r] = (uint8_t)(1u << (r + 1));
    C[d - 1] = poly_low;
}

/* ---------------- Orbit-Sum Decoder & ISD for Minimum Witness Weight t ---------------- */

/* For a congruence generator P of order ord acting on Alt_m(F_2), enumerate all orbits
 * (or sampled orbits for m=8), compute each orbit's minor-sum vector, find rank, e0_in_span,
 * and if e0_in_span == 1 (for m=4,6), run randomized Gaussian ISD to find low-weight witnesses! */
static void audit_alt_congruence_family(const MinorTable *mt, const char *label,
                                        const uint8_t *P, int ord, int max_orbits, int do_isd) {
    int m = mt->m;
    int nbits = m * (m - 1) / 2;
    int nw = mt->nwords;

    F2Basis basis;
    f2basis_init(&basis, mt->K, mt->K);

    /* Store orbit vectors for ISD if m <= 6 and do_isd */
    int cap = (do_isd && m <= 6) ? 6000 : 1;
    uint64_t *orb_vecs = (uint64_t *)malloc((size_t)cap * (size_t)nw * sizeof(uint64_t));
    int *orb_sz = (int *)malloc((size_t)cap * sizeof(int));
    int n_orbs = 0;

    uint64_t *sum_v = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
    uint64_t *tmp_v = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
    if (!orb_vecs || !orb_sz || !sum_v || !tmp_v) { fprintf(stderr, "OOM\n"); exit(1); }

    uint8_t *visited = NULL;
    int total_mats = (nbits <= 15) ? (1 << nbits) : 0;
    if (total_mats > 0) visited = (uint8_t *)calloc((size_t)total_mats, 1);

    uint64_t rng = 0x20261217A176ULL ^ (uint64_t)(m * 1009 + ord * 37);
    int iter_limit = (total_mats > 0) ? total_mats : max_orbits;
    int total_orbits_seen = 0;

    for (int it = 0; it < iter_limit; it++) {
        uint32_t mask;
        if (total_mats > 0) {
            if (visited[it]) continue;
            mask = (uint32_t)it;
        } else {
            if (it == 0) mask = 0;
            else mask = (uint32_t)(xorshift64(&rng) & ((1u << nbits) - 1u));
        }

        uint8_t A0[8], cur[8], nxt[8];
        build_alt_mat(m, mask, A0);
        memcpy(cur, A0, 8);
        memset(sum_v, 0, (size_t)nw * sizeof(uint64_t));
        int sz = 0;
        for (int step = 0; step < ord; step++) {
            /* Mark visited if full enumeration */
            if (visited) {
                uint32_t cmask = 0;
                int bit = 0;
                for (int r = 0; r < m; r++) {
                    for (int c = r + 1; c < m; c++) {
                        if ((cur[r] >> c) & 1u) cmask |= (1u << bit);
                        bit++;
                    }
                }
                visited[cmask] = 1;
            }
            compute_minor_vec(mt, cur, tmp_v);
            for (int w = 0; w < nw; w++) sum_v[w] ^= tmp_v[w];
            sz++;
            mat_congruence(m, P, cur, nxt);
            if (mat_eq(m, nxt, A0)) break;
            memcpy(cur, nxt, 8);
        }
        total_orbits_seen++;

        /* Keep unique nonzero orbit vectors (plus zero-matrix orbit) for ISD */
        int nonzero = 0;
        for (int w = 0; w < nw; w++) if (sum_v[w]) { nonzero = 1; break; }
        if (nonzero) {
            if (do_isd && m <= 6 && n_orbs < cap) {
                memcpy(&orb_vecs[(size_t)n_orbs * (size_t)nw], sum_v, (size_t)nw * sizeof(uint64_t));
                orb_sz[n_orbs] = sz;
                n_orbs++;
            }
            memcpy(tmp_v, sum_v, (size_t)nw * sizeof(uint64_t));
            f2basis_insert(&basis, tmp_v);
        }
    }

    int e0 = f2basis_contains_e0(&basis);
    int best_wt = -1;

    /* If e0_in_span == 1 and do_isd (m <= 6), run randomized Gaussian-elimination ISD to find minimum weight t */
    if (e0 && do_isd && m <= 6 && n_orbs > 0) {
        int rk = basis.rank;
        int *perm = (int *)malloc((size_t)n_orbs * sizeof(int));
        int *chosen = (int *)malloc((size_t)rk * sizeof(int));
        uint64_t *piv_v = (uint64_t *)malloc((size_t)rk * (size_t)nw * sizeof(uint64_t));
        uint64_t *piv_comb = (uint64_t *)malloc((size_t)rk * (size_t)((rk + 63) / 64) * sizeof(uint64_t));
        int *piv_b = (int *)malloc((size_t)rk * sizeof(int));
        int cw = (rk + 63) / 64;
        uint64_t *cur_v = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
        uint64_t *cur_c = (uint64_t *)malloc((size_t)cw * sizeof(uint64_t));

        for (int i = 0; i < n_orbs; i++) perm[i] = i;
        int trials = (rk <= 40) ? 400 : 120;
        for (int tr = 0; tr < trials; tr++) {
            /* Shuffle perm; bias small orbits (sz == 1) to front on half the trials */
            for (int i = n_orbs - 1; i > 0; i--) {
                int j = (int)(xorshift64(&rng) % (uint64_t)(i + 1));
                int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
            }
            if (tr % 2 == 0) {
                /* Put size-1 orbits first */
                int p = 0;
                for (int i = 0; i < n_orbs; i++) {
                    if (orb_sz[perm[i]] == 1) {
                        int t = perm[p]; perm[p] = perm[i]; perm[i] = t;
                        p++;
                    }
                }
            }
            int cur_rk = 0;
            for (int idx = 0; idx < n_orbs && cur_rk < rk; idx++) {
                int oi = perm[idx];
                memcpy(cur_v, &orb_vecs[(size_t)oi * (size_t)nw], (size_t)nw * sizeof(uint64_t));
                memset(cur_c, 0, (size_t)cw * sizeof(uint64_t));
                for (int i = 0; i < cur_rk; i++) {
                    int pb = piv_b[i];
                    if ((cur_v[pb >> 6] >> (pb & 63)) & 1ULL) {
                        const uint64_t *pv = &piv_v[(size_t)i * (size_t)nw];
                        for (int w = 0; w < nw; w++) cur_v[w] ^= pv[w];
                        const uint64_t *pc = &piv_comb[(size_t)i * (size_t)cw];
                        for (int w = 0; w < cw; w++) cur_c[w] ^= pc[w];
                    }
                }
                int first = -1;
                for (int w = 0; w < nw; w++) {
                    if (cur_v[w]) { first = (w << 6) + __builtin_ctzll(cur_v[w]); break; }
                }
                if (first < 0) continue;
                cur_c[cur_rk >> 6] |= (1ULL << (cur_rk & 63));
                piv_b[cur_rk] = first;
                chosen[cur_rk] = oi;
                memcpy(&piv_v[(size_t)cur_rk * (size_t)nw], cur_v, (size_t)nw * sizeof(uint64_t));
                memcpy(&piv_comb[(size_t)cur_rk * (size_t)cw], cur_c, (size_t)cw * sizeof(uint64_t));
                cur_rk++;
            }
            /* Reduce e_0 */
            memset(cur_v, 0, (size_t)nw * sizeof(uint64_t));
            cur_v[0] = 1ULL;
            memset(cur_c, 0, (size_t)cw * sizeof(uint64_t));
            for (int i = 0; i < cur_rk; i++) {
                int pb = piv_b[i];
                if ((cur_v[pb >> 6] >> (pb & 63)) & 1ULL) {
                    const uint64_t *pv = &piv_v[(size_t)i * (size_t)nw];
                    for (int w = 0; w < nw; w++) cur_v[w] ^= pv[w];
                    const uint64_t *pc = &piv_comb[(size_t)i * (size_t)cw];
                    for (int w = 0; w < cw; w++) cur_c[w] ^= pc[w];
                }
            }
            int ok = 1;
            for (int w = 0; w < nw; w++) if (cur_v[w]) { ok = 0; break; }
            if (ok) {
                int wt = 0;
                for (int i = 0; i < cur_rk; i++) {
                    if ((cur_c[i >> 6] >> (i & 63)) & 1ULL) wt += orb_sz[chosen[i]];
                }
                if (best_wt < 0 || wt < best_wt) best_wt = wt;
            }
        }
        free(perm); free(chosen); free(piv_v); free(piv_comb); free(piv_b);
        free(cur_v); free(cur_c);
    }

    printf("ALT_ORBIT label=%s m=%d ord=%d orbits=%d rank=%d K=%d e0=%d best_t=%d\n",
           label, m, ord, total_orbits_seen, basis.rank, mt->K, e0, best_wt);

    free(visited);
    free(orb_vecs);
    free(orb_sz);
    free(sum_v);
    free(tmp_v);
    f2basis_free(&basis);
}

int main(void) {
    MinorTable mt4, mt6, mt8;
    init_minor_table(&mt4, 4);
    init_minor_table(&mt6, 6);
    init_minor_table(&mt8, 8);
    uint64_t *vec = (uint64_t *)malloc((size_t)mt8.nwords * sizeof(uint64_t));
    if (!vec) { fprintf(stderr, "OOM\n"); return 1; }
    uint64_t rng = 0x20261217CAFEULL;

    /* ==================== PART 2A: NON-ASSOCIATIVE / CLIFFORD / EXTERIOR ==================== */

    /* 1. m=4 Clifford Cl_2 (Arf=0 split & Arf=1 non-split quaternion) */
    for (int arf = 0; arf <= 1; arf++) {
        uint8_t qd[3] = {(uint8_t)arf, (uint8_t)arf, 0};
        uint8_t qb[3][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 0}};
        uint8_t mult[8][8];
        init_clifford_table(2, qd, qb, mult);
        F2Basis b; f2basis_init(&b, mt4.K, mt4.K);
        int det1_cnt = 0;
        for (int x = 0; x < 16; x++) {
            uint8_t L[8];
            build_left_mul_mat(4, mult, (uint8_t)x, L);
            compute_minor_vec(&mt4, L, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=Cl2_Arf%d_m4 m=4 samples=16 det1=%d rank=%d K=%d e0=%d\n",
               arf, det1_cnt, b.rank, mt4.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* 2. m=4 Non-Associative 4D Twisted Loop Algebra (modify e_2*e_3 to break associativity) */
    {
        uint8_t qd[3] = {1, 1, 0};
        uint8_t qb[3][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 0}};
        uint8_t mult[8][8];
        init_clifford_table(2, qd, qb, mult);
        /* Break associativity: set e_1*e_3 ^= e_2, e_2*e_3 ^= 1 */
        mult[1][3] ^= (1u << 2);
        mult[2][3] ^= (1u << 0);
        F2Basis b; f2basis_init(&b, mt4.K, mt4.K);
        int det1_cnt = 0;
        for (int x = 0; x < 16; x++) {
            uint8_t L[8];
            build_left_mul_mat(4, mult, (uint8_t)x, L);
            compute_minor_vec(&mt4, L, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=NonAssoc_Loop4_m4 m=4 samples=16 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b.rank, mt4.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* 3. m=4 F_4-Hermitian 2x2 (reduced norm degree 2 = m/2) */
    {
        F2Basis b; f2basis_init(&b, mt4.K, mt4.K);
        int det1_cnt = 0;
        for (uint32_t code = 0; code < 16; code++) {
            uint8_t M[8];
            build_hermitian_f4(2, code, M);
            compute_minor_vec(&mt4, M, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=Herm2_F4_m4 m=4 samples=16 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b.rank, mt4.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* 4. m=4 Symplectic Hamiltonian Sp_4 (J*A symmetric, 1024 matrices) */
    {
        F2Basis b; f2basis_init(&b, mt4.K, mt4.K);
        int det1_cnt = 0;
        for (uint64_t code = 0; code < 1024; code++) {
            uint8_t M[8];
            build_sp_ham_mat(2, code, M);
            compute_minor_vec(&mt4, M, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=Sp4_Ham_m4 m=4 samples=1024 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b.rank, mt4.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* 5. m=6 Exterior Power Lambda^2(M_4(F_2)) (sampled 4000 matrices from M_4) */
    {
        F2Basis b; f2basis_init(&b, mt6.K, mt6.K);
        int det1_cnt = 0;
        for (int s = 0; s < 4000; s++) {
            uint32_t a4 = (s == 0) ? 0u : (uint32_t)(xorshift64(&rng) & 0xFFFFu);
            uint8_t A4[4], L6[8];
            for (int r = 0; r < 4; r++) A4[r] = (uint8_t)((a4 >> (4 * r)) & 0xFu);
            build_ext2_m6(A4, L6);
            compute_minor_vec(&mt6, L6, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=Ext2_M4_m6 m=6 samples=4000 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b.rank, mt6.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* 6. m=6 F_4-Hermitian 3x3 (512 matrices, reduced norm degree 3 = m/2) */
    {
        F2Basis b; f2basis_init(&b, mt6.K, mt6.K);
        int det1_cnt = 0;
        for (uint32_t code = 0; code < 512; code++) {
            uint8_t M[8];
            build_hermitian_f4(3, code, M);
            compute_minor_vec(&mt6, M, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=Herm3_F4_m6 m=6 samples=512 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b.rank, mt6.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* 7. m=6 Symplectic Hamiltonian Sp_6 (dim 21, sampled 3000 matrices) */
    {
        F2Basis b; f2basis_init(&b, mt6.K, mt6.K);
        int det1_cnt = 0;
        for (int s = 0; s < 3000; s++) {
            uint64_t code = (s == 0) ? 0ULL : (xorshift64(&rng) & ((1ULL << 21) - 1ULL));
            uint8_t M[8];
            build_sp_ham_mat(3, code, M);
            compute_minor_vec(&mt6, M, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=Sp6_Ham_m6 m=6 samples=3000 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b.rank, mt6.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* 8. m=8 Clifford Cl_3(F_2) regular rep (256 matrices) */
    {
        uint8_t qd[3] = {1, 1, 1};
        uint8_t qb[3][3] = {{0, 1, 0}, {1, 0, 0}, {0, 0, 0}};
        uint8_t mult[8][8];
        init_clifford_table(3, qd, qb, mult);
        F2Basis b; f2basis_init(&b, mt8.K, 512);
        int det1_cnt = 0;
        for (int x = 0; x < 256; x++) {
            uint8_t L[8];
            build_left_mul_mat(8, mult, (uint8_t)x, L);
            compute_minor_vec(&mt8, L, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=Cl3_Reg_m8 m=8 samples=256 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b.rank, mt8.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* 9. m=8 Spinor Cl(Q_6) gamma vectors (64 matrices, det = Q_0(v)^4 = Q_0(v)) & deg<=2 spinors */
    {
        uint8_t G[6][8];
        build_spinor_cl6_gammas(G);
        /* 9a: Pure gamma vectors (64 matrices) */
        F2Basis b1; f2basis_init(&b1, mt8.K, 128);
        int det1_cnt = 0;
        for (int v = 0; v < 64; v++) {
            uint8_t M[8] = {0};
            for (int i = 0; i < 6; i++) {
                if ((v >> i) & 1) for (int r = 0; r < 8; r++) M[r] ^= G[i][r];
            }
            compute_minor_vec(&mt8, M, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b1, vec);
        }
        printf("NONFIELD label=Spinor_Cl6_Vec_m8 m=8 samples=64 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b1.rank, mt8.K, f2basis_contains_e0(&b1));
        f2basis_free(&b1);

        /* 9b: Spinor deg <= 2 (I_8 + 6 vectors + 15 bivectors = dim 22, sampled 800) */
        uint8_t Biv[15][8];
        int nb = 0;
        for (int i = 0; i < 6; i++) {
            for (int j = i + 1; j < 6; j++) {
                mat_mul(8, G[i], G[j], Biv[nb++]);
            }
        }
        F2Basis b2; f2basis_init(&b2, mt8.K, 900);
        det1_cnt = 0;
        for (int s = 0; s < 800; s++) {
            uint32_t mask = (s == 0) ? 0u : (uint32_t)(xorshift64(&rng) & ((1u << 22) - 1u));
            uint8_t M[8] = {0};
            if (mask & 1u) for (int r = 0; r < 8; r++) M[r] ^= (uint8_t)(1u << r);
            for (int i = 0; i < 6; i++) {
                if ((mask >> (1 + i)) & 1u) for (int r = 0; r < 8; r++) M[r] ^= G[i][r];
            }
            for (int j = 0; j < 15; j++) {
                if ((mask >> (7 + j)) & 1u) for (int r = 0; r < 8; r++) M[r] ^= Biv[j][r];
            }
            compute_minor_vec(&mt8, M, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b2, vec);
        }
        printf("NONFIELD label=Spinor_Cl6_Deg2_m8 m=8 samples=800 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b2.rank, mt8.K, f2basis_contains_e0(&b2));
        f2basis_free(&b2);
    }

    /* 10. m=8 Zorn Split Octonions O_s(F_2) (non-associative composition algebra, deg-2 norm!) */
    {
        uint8_t mult[8][8];
        init_zorn_table(mult);
        F2Basis b; f2basis_init(&b, mt8.K, 512);
        int det1_cnt = 0;
        for (int x = 0; x < 256; x++) {
            uint8_t L[8];
            build_left_mul_mat(8, mult, (uint8_t)x, L);
            compute_minor_vec(&mt8, L, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=Zorn_SplitOct_m8 m=8 samples=256 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b.rank, mt8.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* 11. m=8 Cayley-Dickson Octonion mod 2 (Fano plane, 256 matrices) */
    {
        uint8_t mult[8][8];
        init_cayley_dickson_mod2(mult);
        F2Basis b; f2basis_init(&b, mt8.K, 512);
        int det1_cnt = 0;
        for (int x = 0; x < 256; x++) {
            uint8_t L[8];
            build_left_mul_mat(8, mult, (uint8_t)x, L);
            compute_minor_vec(&mt8, L, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=CayleyDickson_Mod2_m8 m=8 samples=256 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b.rank, mt8.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* 12. m=8 F_4-Hermitian 4x4 (dim 16, sampled 1000 matrices, reduced norm degree 4 = m/2) */
    {
        F2Basis b; f2basis_init(&b, mt8.K, 1100);
        int det1_cnt = 0;
        for (int s = 0; s < 1000; s++) {
            uint32_t code = (s == 0) ? 0u : (uint32_t)(xorshift64(&rng) & 0xFFFFu);
            uint8_t M[8];
            build_hermitian_f4(4, code, M);
            compute_minor_vec(&mt8, M, vec);
            if (vec[0] & 1ULL) det1_cnt++;
            f2basis_insert(&b, vec);
        }
        printf("NONFIELD label=Herm4_F4_m8 m=8 samples=1000 det1=%d rank=%d K=%d e0=%d\n",
               det1_cnt, b.rank, mt8.K, f2basis_contains_e0(&b));
        f2basis_free(&b);
    }

    /* ==================== PART 2B: ALTERNATING & SYMPLECTIC ORBITS (m=4, 6, 8) ==================== */

    /* m=4: Alt4 control (ord 1) and Alt4_S8 (ord 7 on indices {1,2,3}) */
    {
        uint8_t I4[8] = {1, 2, 4, 8, 0, 0, 0, 0};
        audit_alt_congruence_family(&mt4, "Alt4_Full_ord1", I4, 1, 64, 1);

        /* P = diag(1, C(x^3+x+1)) of order 7 */
        uint8_t C3[8], P4[8] = {0};
        build_companion(3, 3u, C3); /* x^3 + x + 1 */
        P4[0] = 1u;
        for (int r = 0; r < 3; r++) P4[1 + r] = (uint8_t)(C3[r] << 1);
        audit_alt_congruence_family(&mt4, "Alt4_F8_ord7", P4, 7, 64, 1);
    }

    /* m=6: Full Alt6 + Congruence Orbits of Orders 7, 9, 15, 21, 31, 63 */
    {
        /* Full Alt_6(F_2) rank check (32,768 matrices) */
        F2Basis b; f2basis_init(&b, mt6.K, mt6.K);
        for (uint32_t mask = 0; mask < 32768u; mask++) {
            uint8_t A[8];
            build_alt_mat(6, mask, A);
            compute_minor_vec(&mt6, A, vec);
            f2basis_insert(&b, vec);
        }
        printf("ALT_FULL label=Alt6_Full m=6 total=32768 rank=%d K=%d e0=%d\n",
               b.rank, mt6.K, f2basis_contains_e0(&b));
        f2basis_free(&b);

        /* Ord 7: diag(I_3, C(x^3+x+1)) */
        uint8_t C3[8], P[8];
        build_companion(3, 3u, C3);
        memset(P, 0, 8);
        P[0] = 1; P[1] = 2; P[2] = 4;
        for (int r = 0; r < 3; r++) P[3 + r] = (uint8_t)(C3[r] << 3);
        audit_alt_congruence_family(&mt6, "Alt6_I3_C3_ord7", P, 7, 32768, 1);

        /* Ord 7: diag(C(x^3+x+1), C(x^3+x+1)) */
        memset(P, 0, 8);
        for (int r = 0; r < 3; r++) {
            P[r] = C3[r];
            P[3 + r] = (uint8_t)(C3[r] << 3);
        }
        audit_alt_congruence_family(&mt6, "Alt6_C3_C3_ord7", P, 7, 32768, 1);

        /* Ord 15: diag(I_2, C(x^4+x+1)) */
        uint8_t C4[8];
        build_companion(4, 3u, C4); /* x^4 + x + 1, order 15 */
        memset(P, 0, 8);
        P[0] = 1; P[1] = 2;
        for (int r = 0; r < 4; r++) P[2 + r] = (uint8_t)(C4[r] << 2);
        audit_alt_congruence_family(&mt6, "Alt6_I2_C4_ord15", P, 15, 32768, 1);

        /* Ord 15: diag(C(x^2+x+1), C(x^4+x+1)) */
        uint8_t C2[8];
        build_companion(2, 3u, C2); /* x^2 + x + 1, order 3 */
        memset(P, 0, 8);
        for (int r = 0; r < 2; r++) P[r] = C2[r];
        for (int r = 0; r < 4; r++) P[2 + r] = (uint8_t)(C4[r] << 2);
        audit_alt_congruence_family(&mt6, "Alt6_C2_C4_ord15", P, 15, 32768, 1);

        /* Ord 21: diag(C(x^2+x+1), I_1, C(x^3+x+1)) */
        memset(P, 0, 8);
        for (int r = 0; r < 2; r++) P[r] = C2[r];
        P[2] = 4;
        for (int r = 0; r < 3; r++) P[3 + r] = (uint8_t)(C3[r] << 3);
        audit_alt_congruence_family(&mt6, "Alt6_C2_I1_C3_ord21", P, 21, 32768, 1);

        /* Ord 31: diag(1, C(x^5+x^2+1)) -> exact generalization of Alt4_S8! */
        uint8_t C5[8];
        build_companion(5, 5u, C5); /* x^5 + x^2 + 1, primitive order 31 */
        memset(P, 0, 8);
        P[0] = 1;
        for (int r = 0; r < 5; r++) P[1 + r] = (uint8_t)(C5[r] << 1);
        audit_alt_congruence_family(&mt6, "Alt6_F32_ord31", P, 31, 32768, 1);

        /* Ord 63: Singer cycle C(x^6+x+1) on all 6 indices */
        uint8_t C6[8];
        build_companion(6, 3u, C6); /* x^6 + x + 1, primitive order 63 */
        audit_alt_congruence_family(&mt6, "Alt6_F64_ord63", C6, 63, 32768, 1);
    }

    /* m=8: Alternating congruence orbits (ord 15, 31, 127) */
    {
        uint8_t C4[8], C7[8], P[8];
        build_companion(4, 3u, C4);
        memset(P, 0, 8);
        for (int r = 0; r < 4; r++) {
            P[r] = C4[r];
            P[4 + r] = (uint8_t)(C4[r] << 4);
        }
        audit_alt_congruence_family(&mt8, "Alt8_C4_C4_ord15", P, 15, 400, 0);

        build_companion(7, 3u, C7); /* x^7 + x + 1, primitive order 127 */
        memset(P, 0, 8);
        P[0] = 1;
        for (int r = 0; r < 7; r++) P[1 + r] = (uint8_t)(C7[r] << 1);
        audit_alt_congruence_family(&mt8, "Alt8_F128_ord127", P, 127, 400, 0);
    }

    free(vec);
    return 0;
}
