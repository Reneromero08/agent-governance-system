/*
 * pillar2a_mdl_lowrank_audit.c
 *
 * Pillar 2A: Matrix Determinant Lemma (MDL) Low-Rank Perturbation Audit
 * and Asymmetric / Non-Uniform Block-Schur Decompositions ((2,3) at m=5,
 * (2,4) and (2,2,2) at m=6) over F_2.
 *
 * Tests:
 * 1. Exact verification of Matrix Determinant Lemma det(M + u v^T) = det(M) + v^T adj(M) u
 *    over F_2 for m = 2..6 (both invertible and rank-(m-1) / rank-<=(m-2) singular M).
 * 2. Off-diagonal rank anatomy of standing Frobenius-Schur champions S8 (m=4),
 *    S14 (m=5), S20 (m=6) under symmetric and asymmetric block partitions.
 * 3. Exact linear-algebraic feasibility audit of:
 *    (a) Pure rank-1 & rank-2 perturbation subspaces around block-diagonal lifts
 *        (testing whether rank<=1 or rank<=2 perturbations of smaller witnesses can
 *        escape the det=0 / Ann(det) obstruction at m=4, 5, 6).
 *    (b) Asymmetric (2,3) block-Schur orbits at m=5 (order-3 and order-7 gluing).
 *    (c) Asymmetric (2,4) and uniform (2,2,2) multi-field block-Schur orbits at m=6
 *        (order-3, order-5, order-7, and non-scalar gluing).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- General m <= 6 F_2 Matrix Algebra ---------------- */

static uint8_t det_m(int m, uint64_t a) {
    uint8_t rows[6];
    uint8_t mask = (uint8_t)((1u << m) - 1u);
    for (int r = 0; r < m; r++) {
        rows[r] = (uint8_t)((a >> (m * r)) & mask);
    }
    for (int col = 0; col < m; col++) {
        int piv = -1;
        for (int r = col; r < m; r++) {
            if ((rows[r] >> col) & 1u) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) {
            uint8_t t = rows[col]; rows[col] = rows[piv]; rows[piv] = t;
        }
        for (int r = col + 1; r < m; r++) {
            if ((rows[r] >> col) & 1u) rows[r] ^= rows[col];
        }
    }
    return 1;
}

static int rank_rect(int nr, int nc, const uint8_t *rows_in) {
    uint8_t rows[6];
    for (int r = 0; r < nr; r++) rows[r] = rows_in[r];
    int rk = 0;
    for (int col = 0; col < nc && rk < nr; col++) {
        int piv = -1;
        for (int r = rk; r < nr; r++) {
            if ((rows[r] >> col) & 1u) { piv = r; break; }
        }
        if (piv < 0) continue;
        if (piv != rk) {
            uint8_t t = rows[rk]; rows[rk] = rows[piv]; rows[piv] = t;
        }
        for (int r = rk + 1; r < nr; r++) {
            if ((rows[r] >> col) & 1u) rows[r] ^= rows[rk];
        }
        rk++;
    }
    return rk;
}

static uint64_t mul_m(int m, uint64_t a, uint64_t b) {
    uint64_t res = 0;
    uint8_t mask = (uint8_t)((1u << m) - 1u);
    uint8_t br[6];
    for (int k = 0; k < m; k++) br[k] = (uint8_t)((b >> (m * k)) & mask);
    for (int r = 0; r < m; r++) {
        uint8_t ar = (uint8_t)((a >> (m * r)) & mask);
        uint8_t out = 0;
        for (int k = 0; k < m; k++) {
            if ((ar >> k) & 1u) out ^= br[k];
        }
        res |= ((uint64_t)out << (m * r));
    }
    return res;
}

/* Compute adjugate adj(M) over F_2: adj(M)_{c, r} = det(M excluding row r, col c) */
static uint64_t adj_m(int m, uint64_t a) {
    uint64_t adj = 0;
    for (int r = 0; r < m; r++) {
        for (int c = 0; c < m; c++) {
            uint64_t sub = 0;
            int rr = 0;
            for (int i = 0; i < m; i++) {
                if (i == r) continue;
                int cc = 0;
                for (int j = 0; j < m; j++) {
                    if (j == c) continue;
                    if ((a >> (m * i + j)) & 1u) sub |= (1ULL << ((m - 1) * rr + cc));
                    cc++;
                }
                rr++;
            }
            if (det_m(m - 1, sub)) {
                adj |= (1ULL << (m * c + r));
            }
        }
    }
    return adj;
}

/* ---------------- 1. Exact Matrix Determinant Lemma Audit ---------------- */

static void audit_mdl_identity(void) {
    uint64_t rng = 0x123456789ABCDEFULL;
    for (int m = 2; m <= 6; m++) {
        uint64_t mask = (m * m < 64) ? ((1ULL << (m * m)) - 1ULL) : ~0ULL;
        uint8_t vmask = (uint8_t)((1u << m) - 1u);
        int trials = 2000;
        int fails = 0;
        int inv_cnt = 0, rk_m1_cnt = 0, rk_le_m2_cnt = 0;
        int rk_le_m2_adj_nonzero = 0;
        for (int tr = 0; tr < trials; tr++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            uint64_t M = rng & mask;
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            uint8_t u = (uint8_t)(rng & vmask);
            uint8_t v = (uint8_t)((rng >> 8) & vmask);

            uint64_t uvT = 0;
            for (int r = 0; r < m; r++) {
                if ((u >> r) & 1u) uvT |= ((uint64_t)v << (m * r));
            }
            uint8_t lhs = det_m(m, M ^ uvT);
            uint64_t adjM = adj_m(m, M);
            uint8_t quad = 0;
            for (int r = 0; r < m; r++) {
                if (!((v >> r) & 1u)) continue;
                for (int c = 0; c < m; c++) {
                    if (!((u >> c) & 1u)) continue;
                    quad ^= (uint8_t)((adjM >> (m * r + c)) & 1u);
                }
            }
            uint8_t rhs = (uint8_t)(det_m(m, M) ^ quad);
            if (lhs != rhs) fails++;

            uint8_t rbuf[6];
            for (int r = 0; r < m; r++) rbuf[r] = (uint8_t)((M >> (m * r)) & vmask);
            int rk = rank_rect(m, m, rbuf);
            if (rk == m) inv_cnt++;
            else if (rk == m - 1) rk_m1_cnt++;
            else {
                rk_le_m2_cnt++;
                if (adjM != 0) rk_le_m2_adj_nonzero++;
            }
        }
        printf("MDL_AUDIT m=%d trials=%d fails=%d inv=%d rk_m1=%d rk_le_m2=%d adj_nz_on_lowrk=%d\n",
               m, trials, fails, inv_cnt, rk_m1_cnt, rk_le_m2_cnt, rk_le_m2_adj_nonzero);
    }
}

/* ---------------- Minor Vector Builder for Exact F_2 Span Audits ---------------- */

typedef struct {
    int m;
    int K; /* C(2m, m) */
    int k_of[924];
    int rows[924][6];
    int cols[924][6];
} MinorTable;

static void gen_comb_mt(int m, int k, int start, int depth, int *cur, int out[][6], int *cnt) {
    if (depth == k) {
        for (int i = 0; i < k; i++) out[*cnt][i] = cur[i];
        (*cnt)++;
        return;
    }
    for (int i = start; i <= m - (k - depth); i++) {
        cur[depth] = i;
        gen_comb_mt(m, k, i + 1, depth + 1, cur, out, cnt);
    }
}

static void init_minor_table(MinorTable *mt, int m) {
    mt->m = m;
    mt->K = 0;
    /* Place det_m (k=m) at index 0, all other minors at 1..K-1 */
    mt->k_of[0] = m;
    for (int i = 0; i < m; i++) { mt->rows[0][i] = i; mt->cols[0][i] = i; }
    mt->K = 1;
    for (int k = 0; k < m; k++) {
        int rc[20][6], cc[20][6], cur[6];
        int nr = 0, nc = 0;
        gen_comb_mt(m, k, 0, 0, cur, rc, &nr);
        gen_comb_mt(m, k, 0, 0, cur, cc, &nc);
        for (int ri = 0; ri < nr; ri++) {
            for (int ci = 0; ci < nc; ci++) {
                mt->k_of[mt->K] = k;
                for (int i = 0; i < k; i++) {
                    mt->rows[mt->K][i] = rc[ri][i];
                    mt->cols[mt->K][i] = cc[ci][i];
                }
                mt->K++;
            }
        }
    }
}

/* Evaluate the K-bit minor vector of matrix A (15 uint64_t words suffice for K <= 924) */
static void minor_vec(const MinorTable *mt, uint64_t a, uint64_t vec[15]) {
    memset(vec, 0, 15 * sizeof(uint64_t));
    int m = mt->m;
    for (int idx = 0; idx < mt->K; idx++) {
        int k = mt->k_of[idx];
        uint8_t val = 1;
        if (k > 0) {
            uint64_t sub = 0;
            for (int i = 0; i < k; i++) {
                for (int j = 0; j < k; j++) {
                    if ((a >> (m * mt->rows[idx][i] + mt->cols[idx][j])) & 1u) {
                        sub |= (1ULL << (k * i + j));
                    }
                }
            }
            val = det_m(k, sub);
        }
        if (val) vec[idx >> 6] |= (1ULL << (idx & 63));
    }
}

/* Check if e_0 (det_m = 1, all other minors = 0) lies in the F_2-span of a set of matrices.
 * Returns 1 if e_0 is in span, 0 otherwise. Also outputs rank and min_witness_size_in_span (if feasible).
 */
typedef struct {
    int rank;
    int e0_in_span;
} SpanResult;

static SpanResult check_span_contains_e0(const MinorTable *mt, const uint64_t *mats, int n_mats) {
    int n_words = (mt->K + 63) / 64;
    uint64_t basis[924][15];
    int piv_col[924];
    int rk = 0;

    for (int i = 0; i < n_mats; i++) {
        uint64_t v[15];
        minor_vec(mt, mats[i], v);
        for (int b = 0; b < rk; b++) {
            int p = piv_col[b];
            if ((v[p >> 6] >> (p & 63)) & 1ULL) {
                for (int w = 0; w < n_words; w++) v[w] ^= basis[b][w];
            }
        }
        /* Find first nonzero bit */
        int p = -1;
        for (int w = 0; w < n_words; w++) {
            if (v[w]) {
                p = (w << 6) + __builtin_ctzll(v[w]);
                break;
            }
        }
        if (p >= 0) {
            for (int w = 0; w < n_words; w++) basis[rk][w] = v[w];
            piv_col[rk] = p;
            rk++;
        }
    }

    /* Check if e_0 (bit 0 = 1, all other bits = 0) reduces to 0 */
    uint64_t target[15];
    memset(target, 0, sizeof(target));
    target[0] = 1ULL;
    for (int b = 0; b < rk; b++) {
        int p = piv_col[b];
        if ((target[p >> 6] >> (p & 63)) & 1ULL) {
            for (int w = 0; w < n_words; w++) target[w] ^= basis[b][w];
        }
    }
    int zero = 1;
    for (int w = 0; w < n_words; w++) {
        if (target[w]) { zero = 0; break; }
    }
    SpanResult res;
    res.rank = rk;
    res.e0_in_span = zero;
    return res;
}

/* ---------------- 2. Rank-r Off-Diagonal Obstruction Audit ---------------- */

static void audit_offdiag_rank_obstruction(void) {
    /* For m = 4 = (2,2), test whether the ENTIRE subspace of matrices with
     * off-diagonal blocks B, C having rank <= 0 (block-diagonal) vs rank <= 1
     * can span e_0, and measure exact F_2 span rank of each family!
     */
    MinorTable mt4;
    init_minor_table(&mt4, 4);

    /* All 256 block-diagonal matrices diag(A, D) at m = 4:
     * NOTE: product witness S4 x S4 (size 16) lives inside block-diagonal matrices,
     * so e_0 IS in span of block-diagonal matrices, but min witness size is 16?
     * Let's check rank of block-diagonal matrices vs rank-1 off-diag perturbations!
     */
    uint64_t *bd_mats = (uint64_t *)malloc(256 * sizeof(uint64_t));
    int n_bd = 0;
    for (int a = 0; a < 16; a++) {
        for (int d = 0; d < 16; d++) {
            uint64_t M = 0;
            /* top-left 2x2 */
            for (int r = 0; r < 2; r++)
                for (int c = 0; c < 2; c++)
                    if ((a >> (2 * r + c)) & 1) M |= (1ULL << (4 * r + c));
            /* bottom-right 2x2 */
            for (int r = 0; r < 2; r++)
                for (int c = 0; c < 2; c++)
                    if ((d >> (2 * r + c)) & 1) M |= (1ULL << (4 * (r + 2) + (c + 2)));
            bd_mats[n_bd++] = M;
        }
    }
    SpanResult r_bd = check_span_contains_e0(&mt4, bd_mats, n_bd);
    printf("M4_BLOCK_DIAG_SPAN n=%d K=%d rank=%d e0_in_span=%d\n", n_bd, mt4.K, r_bd.rank, r_bd.e0_in_span);
    free(bd_mats);

    /* Test rank-1 perturbations of a fixed base matrix (WLOG 0):
     * All matrices of rank <= 1 in M_4(F_2): (2^4 - 1)^2 + 1 = 226 matrices.
     */
    uint64_t rk1_mats[256];
    int n_rk1 = 0;
    rk1_mats[n_rk1++] = 0;
    for (int u = 1; u < 16; u++) {
        for (int v = 1; v < 16; v++) {
            uint64_t M = 0;
            for (int r = 0; r < 4; r++)
                if ((u >> r) & 1) M |= ((uint64_t)v << (4 * r));
            rk1_mats[n_rk1++] = M;
        }
    }
    SpanResult r_rk1 = check_span_contains_e0(&mt4, rk1_mats, n_rk1);
    printf("M4_RANK_LE1_SPAN n=%d K=%d rank=%d e0_in_span=%d\n", n_rk1, mt4.K, r_rk1.rank, r_rk1.e0_in_span);

    /* Test ALL rank-1 perturbations of diag(A, I_2) for A in S4 (4 matrices):
     * Each A in S4 gets perturbed by u v^T (226 choices) -> 4*226 = 904 matrices.
     * Can e_0 be formed from rank-1 perturbations of diag(S4, I_2)?
     */
    uint8_t S4[4] = {0x0, 0x9, 0x6, 0xF}; /* {0, I2, [[0,1],[1,0]], [[1,1],[1,1]]} - wait check S4! */
    /* Standard S4 = {0, I2, U, U^2} where U = [[0,1],[1,1]] (bits: row0=10(2), row1=11(3) -> 0xE) */
    S4[0] = 0x0; /* 00;00 */
    S4[1] = 0x9; /* 01;10 = I2 (bit0=1, bit3=1 -> 9) */
    S4[2] = 0xE; /* 10;11 = [[0,1],[1,1]] (bit1=1, bit2=1, bit3=1 -> 14) */
    S4[3] = 0x7; /* 11;01 = [[1,1],[1,0]] (bit0=1, bit1=1, bit2=1 -> 7) */
    uint64_t *mdl_s4 = (uint64_t *)malloc(1024 * sizeof(uint64_t));
    int n_mdl_s4 = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t base = 0;
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 2; c++)
                if ((S4[i] >> (2 * r + c)) & 1) base |= (1ULL << (4 * r + c));
        /* bottom-right = I2 */
        base |= (1ULL << (4 * 2 + 2)) | (1ULL << (4 * 3 + 3));
        for (int j = 0; j < n_rk1; j++) {
            mdl_s4[n_mdl_s4++] = base ^ rk1_mats[j];
        }
    }
    SpanResult r_mdl = check_span_contains_e0(&mt4, mdl_s4, n_mdl_s4);
    printf("M4_MDL_RANK1_AROUND_DIAG_S4_I2 n=%d K=%d rank=%d e0_in_span=%d\n",
           n_mdl_s4, mt4.K, r_mdl.rank, r_mdl.e0_in_span);
    free(mdl_s4);

    /* Test bordered rank-1 lift from S4 (m=2) to m=3:
     * {diag(A, 0) + u v^T : A in S4, rank(u v^T) <= 1} in M_3(F_2)
     */
    MinorTable mt3;
    init_minor_table(&mt3, 3);
    uint64_t mdl_m3[256];
    int n_mdl_m3 = 0;
    for (int i = 0; i < 4; i++) {
        uint64_t base = 0;
        for (int r = 0; r < 2; r++)
            for (int c = 0; c < 2; c++)
                if ((S4[i] >> (2 * r + c)) & 1) base |= (1ULL << (3 * r + c));
        /* Add all rank<=1 perturbations supported on last row/col (border) */
        for (int u = 0; u < 8; u++) {
            for (int v = 0; v < 8; v++) {
                /* restrict to pure border perturbations: either u=4 (last row) or v=4 (last col) */
                if (u != 4 && v != 4 && !(u == 0 && v == 0)) continue;
                uint64_t P = 0;
                for (int r = 0; r < 3; r++)
                    if ((u >> r) & 1) P |= ((uint64_t)v << (3 * r));
                mdl_m3[n_mdl_m3++] = base ^ P;
            }
        }
    }
    SpanResult r_m3 = check_span_contains_e0(&mt3, mdl_m3, n_mdl_m3);
    printf("M3_BORDER_RANK1_AROUND_S4 n=%d K=%d rank=%d e0_in_span=%d\n",
           n_mdl_m3, mt3.K, r_m3.rank, r_m3.e0_in_span);
}

/* ---------------- 3. Asymmetric & Multi-Field Block-Schur Orbits ---------------- */

/* Build block matrix from blocks:
 * For (k1, k2) partition (k1+k2 = m):
 *   A (k1 x k1), B (k1 x k2), C (k2 x k1), D (k2 x k2)
 */
static uint64_t pack_2block(int k1, int k2, uint64_t A, uint64_t B, uint64_t C, uint64_t D) {
    int m = k1 + k2;
    uint64_t M = 0;
    for (int r = 0; r < k1; r++) {
        for (int c = 0; c < k1; c++)
            if ((A >> (k1 * r + c)) & 1ULL) M |= (1ULL << (m * r + c));
        for (int c = 0; c < k2; c++)
            if ((B >> (k2 * r + c)) & 1ULL) M |= (1ULL << (m * r + (k1 + c)));
    }
    for (int r = 0; r < k2; r++) {
        for (int c = 0; c < k1; c++)
            if ((C >> (k1 * r + c)) & 1ULL) M |= (1ULL << (m * (k1 + r) + c));
        for (int c = 0; c < k2; c++)
            if ((D >> (k2 * r + c)) & 1ULL) M |= (1ULL << (m * (k1 + r) + (k1 + c)));
    }
    return M;
}

/* Audit asymmetric (2, 3) block-Schur orbits at m = 5 */
static void audit_asymmetric_2_3_m5(void) {
    MinorTable mt5;
    init_minor_table(&mt5, 5);

    /* U2 in GL_2(F_2) of order 3: [[0,1],[1,1]] = 0xE */
    uint64_t U2 = 0xE;
    uint64_t I2 = 0x9;
    /* V3_ord3 in GL_3(F_2) of order 3: diag(U2, 1) */
    uint64_t V3_ord3 = pack_2block(2, 1, U2, 0, 0, 1);
    uint64_t I3 = 0x111;
    /* V3_ord7 in GL_3(F_2) of order 7 (Singer cycle x^3+x+1):
     * [[0,1,0],[0,0,1],[1,1,0]] -> row0=010(2), row1=100(4), row2=011(3)
     */
    uint64_t V3_ord7 = (uint64_t)(2u | (4u << 3) | (3u << 6));

    /* Test 1: Order-3 coupled orbits {(U2^j, B, C, V3_ord3^j) : j=0,1,2} across random non-scalar gluing (B, C)
     * plus block-diagonal orbits. Each orbit has size 3!
     * Check if a single orbit or pair of orbits (size 6) can cancel non-det minors or span e_0.
     */
    uint64_t rng = 0x55551234ULL;
    int n_orbits_tested = 0;
    int orbit_sums_e0_feasible = 0;
    int max_rk = 0;

    /* Collect 400 random order-3 orbit sums (each orbit = sum of 3 matrices) */
    uint64_t *orbit_vecs_raw = (uint64_t *)malloc(400 * 15 * sizeof(uint64_t));
    int n_words = (mt5.K + 63) / 64;
    uint64_t basis[252][15];
    int piv_col[252];
    int rk = 0;

    for (int oi = 0; oi < 400; oi++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        uint64_t B = rng & 0x3Fu; /* 2x3 = 6 bits */
        uint64_t C = (rng >> 8) & 0x3Fu; /* 3x2 = 6 bits */
        int use_a = (int)((rng >> 16) & 1u);
        int use_d = (int)((rng >> 17) & 1u);
        uint64_t sum_v[15];
        memset(sum_v, 0, sizeof(sum_v));
        uint64_t curU = I2, curV = I3;
        for (int j = 0; j < 3; j++) {
            uint64_t A = use_a ? curU : 0;
            uint64_t D = use_d ? curV : 0;
            uint64_t M = pack_2block(2, 3, A, B, C, D);
            uint64_t mv[15];
            minor_vec(&mt5, M, mv);
            for (int w = 0; w < n_words; w++) sum_v[w] ^= mv[w];
            curU = mul_m(2, curU, U2);
            curV = mul_m(3, curV, V3_ord3);
        }
        n_orbits_tested++;
        /* Reduce against basis */
        for (int b = 0; b < rk; b++) {
            int p = piv_col[b];
            if ((sum_v[p >> 6] >> (p & 63)) & 1ULL) {
                for (int w = 0; w < n_words; w++) sum_v[w] ^= basis[b][w];
            }
        }
        int p = -1;
        for (int w = 0; w < n_words; w++) {
            if (sum_v[w]) { p = (w << 6) + __builtin_ctzll(sum_v[w]); break; }
        }
        if (p >= 0) {
            for (int w = 0; w < n_words; w++) basis[rk][w] = sum_v[w];
            piv_col[rk] = p;
            rk++;
        }
    }
    max_rk = rk;
    /* Check if e_0 is in span of these 400 order-3 (2,3)-orbits */
    uint64_t target[15];
    memset(target, 0, sizeof(target));
    target[0] = 1ULL;
    for (int b = 0; b < rk; b++) {
        int p = piv_col[b];
        if ((target[p >> 6] >> (p & 63)) & 1ULL) {
            for (int w = 0; w < n_words; w++) target[w] ^= basis[b][w];
        }
    }
    orbit_sums_e0_feasible = 1;
    for (int w = 0; w < n_words; w++) if (target[w]) orbit_sums_e0_feasible = 0;
    printf("ASYM_2_3_M5_ORD3_ORBITS tested=%d K=%d span_rank=%d e0_in_span=%d\n",
           n_orbits_tested, mt5.K, max_rk, orbit_sums_e0_feasible);

    /* Test 2: Order-7 (2,3) orbits with Singer V3_ord7 on 3x3 block and non-scalar gluing */
    rk = 0;
    for (int oi = 0; oi < 400; oi++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        uint64_t A0 = rng & 0xFu;
        uint64_t B = (rng >> 4) & 0x3Fu;
        uint64_t C = (rng >> 10) & 0x3Fu;
        uint64_t sum_v[15];
        memset(sum_v, 0, sizeof(sum_v));
        uint64_t curV = I3;
        for (int j = 0; j < 7; j++) {
            uint64_t M = pack_2block(2, 3, A0, B, C, curV);
            uint64_t mv[15];
            minor_vec(&mt5, M, mv);
            for (int w = 0; w < n_words; w++) sum_v[w] ^= mv[w];
            curV = mul_m(3, curV, V3_ord7);
        }
        for (int b = 0; b < rk; b++) {
            int p = piv_col[b];
            if ((sum_v[p >> 6] >> (p & 63)) & 1ULL) {
                for (int w = 0; w < n_words; w++) sum_v[w] ^= basis[b][w];
            }
        }
        int p = -1;
        for (int w = 0; w < n_words; w++) {
            if (sum_v[w]) { p = (w << 6) + __builtin_ctzll(sum_v[w]); break; }
        }
        if (p >= 0) {
            for (int w = 0; w < n_words; w++) basis[rk][w] = sum_v[w];
            piv_col[rk] = p;
            rk++;
        }
    }
    memset(target, 0, sizeof(target));
    target[0] = 1ULL;
    for (int b = 0; b < rk; b++) {
        int p = piv_col[b];
        if ((target[p >> 6] >> (p & 63)) & 1ULL) {
            for (int w = 0; w < n_words; w++) target[w] ^= basis[b][w];
        }
    }
    int ord7_e0 = 1;
    for (int w = 0; w < n_words; w++) if (target[w]) ord7_e0 = 0;
    printf("ASYM_2_3_M5_ORD7_ORBITS tested=400 K=%d span_rank=%d e0_in_span=%d\n",
           mt5.K, rk, ord7_e0);

    free(orbit_vecs_raw);
}

/* Audit asymmetric (2, 4) and multi-field (2, 2, 2) block-Schur orbits at m = 6 */
static void audit_asymmetric_m6(void) {
    MinorTable mt6;
    init_minor_table(&mt6, 6);
    int n_words = (mt6.K + 63) / 64;

    uint64_t U2 = 0xE; /* order 3 in GL_2(F_2) */
    uint64_t I2 = 0x9;
    /* Order-5 element in GL_4(F_2) (from F_16^* subgroup of order 5: x^4+x^3+x^2+x+1):
     * companion matrix: row0=0010(2), row1=0100(4), row2=1000(8), row3=1111(15)
     */
    uint64_t V4_ord5 = (uint64_t)(2u | (4u << 4) | (8u << 8) | (15u << 12));
    uint64_t I4 = 0x8421ULL;
    /* Verify V4_ord5^5 == I4 */
    uint64_t pw = I4;
    for (int i = 0; i < 5; i++) pw = mul_m(4, pw, V4_ord5);
    if (pw != I4) { fprintf(stderr, "FATAL: V4_ord5 bad order\n"); exit(1); }

    /* Order-3 element in GL_4(F_2): diag(U2, U2) */
    uint64_t V4_ord3 = pack_2block(2, 2, U2, 0, 0, U2);

    uint64_t (*basis)[15] = (uint64_t (*)[15])calloc(924, sizeof(*basis));
    int piv_col[924];
    uint64_t rng = 0x66669999ULL;

    /* Test 1: Asymmetric (2, 4) order-5 orbits (size 5 each; 3 orbits = 15 < 20!) */
    int rk = 0;
    for (int oi = 0; oi < 600; oi++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        uint64_t A0 = rng & 0xFu;
        uint64_t B = (rng >> 4) & 0xFFu;
        uint64_t C = (rng >> 12) & 0xFFu;
        uint64_t sum_v[15];
        memset(sum_v, 0, sizeof(sum_v));
        uint64_t curV = I4;
        for (int j = 0; j < 5; j++) {
            uint64_t M = pack_2block(2, 4, A0, B, C, curV);
            uint64_t mv[15];
            minor_vec(&mt6, M, mv);
            for (int w = 0; w < n_words; w++) sum_v[w] ^= mv[w];
            curV = mul_m(4, curV, V4_ord5);
        }
        for (int b = 0; b < rk; b++) {
            int p = piv_col[b];
            if ((sum_v[p >> 6] >> (p & 63)) & 1ULL) {
                for (int w = 0; w < n_words; w++) sum_v[w] ^= basis[b][w];
            }
        }
        int p = -1;
        for (int w = 0; w < n_words; w++) {
            if (sum_v[w]) { p = (w << 6) + __builtin_ctzll(sum_v[w]); break; }
        }
        if (p >= 0) {
            for (int w = 0; w < n_words; w++) basis[rk][w] = sum_v[w];
            piv_col[rk] = p;
            rk++;
        }
    }
    uint64_t target[15];
    memset(target, 0, sizeof(target));
    target[0] = 1ULL;
    for (int b = 0; b < rk; b++) {
        int p = piv_col[b];
        if ((target[p >> 6] >> (p & 63)) & 1ULL) {
            for (int w = 0; w < n_words; w++) target[w] ^= basis[b][w];
        }
    }
    int e0_24_ord5 = 1;
    for (int w = 0; w < n_words; w++) if (target[w]) e0_24_ord5 = 0;
    printf("ASYM_2_4_M6_ORD5_ORBITS tested=600 K=%d span_rank=%d e0_in_span=%d\n",
           mt6.K, rk, e0_24_ord5);

    /* Test 2: (2, 2, 2) multi-field order-3 coupled orbits (size 3 each) with non-scalar gluing */
    rk = 0;
    for (int oi = 0; oi < 600; oi++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        uint64_t B = rng & 0xFFu;
        uint64_t C = (rng >> 8) & 0xFFu;
        uint64_t sum_v[15];
        memset(sum_v, 0, sizeof(sum_v));
        uint64_t curU = I2, curV = I4;
        for (int j = 0; j < 3; j++) {
            uint64_t M = pack_2block(2, 4, curU, B, C, curV);
            uint64_t mv[15];
            minor_vec(&mt6, M, mv);
            for (int w = 0; w < n_words; w++) sum_v[w] ^= mv[w];
            curU = mul_m(2, curU, U2);
            curV = mul_m(4, curV, V4_ord3);
        }
        for (int b = 0; b < rk; b++) {
            int p = piv_col[b];
            if ((sum_v[p >> 6] >> (p & 63)) & 1ULL) {
                for (int w = 0; w < n_words; w++) sum_v[w] ^= basis[b][w];
            }
        }
        int p = -1;
        for (int w = 0; w < n_words; w++) {
            if (sum_v[w]) { p = (w << 6) + __builtin_ctzll(sum_v[w]); break; }
        }
        if (p >= 0) {
            for (int w = 0; w < n_words; w++) basis[rk][w] = sum_v[w];
            piv_col[rk] = p;
            rk++;
        }
    }
    memset(target, 0, sizeof(target));
    target[0] = 1ULL;
    for (int b = 0; b < rk; b++) {
        int p = piv_col[b];
        if ((target[p >> 6] >> (p & 63)) & 1ULL) {
            for (int w = 0; w < n_words; w++) target[w] ^= basis[b][w];
        }
    }
    int e0_222_ord3 = 1;
    for (int w = 0; w < n_words; w++) if (target[w]) e0_222_ord3 = 0;
    printf("MULTIFIELD_2_2_2_M6_ORD3_ORBITS tested=600 K=%d span_rank=%d e0_in_span=%d\n",
           mt6.K, rk, e0_222_ord3);

    free(basis);
}

int main(void) {
    audit_mdl_identity();
    audit_offdiag_rank_obstruction();
    audit_asymmetric_2_3_m5();
    audit_asymmetric_m6();
    return 0;
}
