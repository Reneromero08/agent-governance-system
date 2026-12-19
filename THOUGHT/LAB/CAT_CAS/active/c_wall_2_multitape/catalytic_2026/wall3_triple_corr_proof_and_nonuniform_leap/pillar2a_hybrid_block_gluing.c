/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Triple-Correlation Proof & Non-Uniform Gluing Leap)
 * CORE_TARGET: Pillar 2A -- Non-Uniform Hybrid Block-Gluing Combining S4, S6, Alt4_S8, and S14 with Non-Zero Off-Diagonal Couplings at m=5, 6, 7 (Exact Minor-Span Rank, e0_in_span, and ISD/Greedy Minimum Witness Weight Audit)
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXM 8
#define MAXK 3432
#define MAXW ((MAXK + 63) / 64)

static uint64_t rng_state = 0x202612172A2A2A2AULL;

static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

typedef struct {
    int m;
    uint16_t row[MAXM];
} MatF2;

static int det_f2_rows(const uint16_t *rows_in, int k) {
    if (k == 0) return 1;
    uint16_t a[MAXM];
    for (int i = 0; i < k; i++) a[i] = rows_in[i];
    for (int c = 0; c < k; c++) {
        int piv = -1;
        for (int r = c; r < k; r++) {
            if ((a[r] >> c) & 1u) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != c) { uint16_t t = a[c]; a[c] = a[piv]; a[piv] = t; }
        for (int r = c + 1; r < k; r++) {
            if ((a[r] >> c) & 1u) a[r] ^= a[c];
        }
    }
    return 1;
}

static void mat_mul_small(const uint16_t *A, const uint16_t *B, uint16_t *C, int k) {
    for (int r = 0; r < k; r++) {
        uint16_t out = 0;
        uint16_t ar = A[r];
        for (int j = 0; j < k; j++) {
            if ((ar >> j) & 1u) out ^= B[j];
        }
        C[r] = out;
    }
}

/* ---------------- Canonical Building-Block Witnesses: S4, S6, Alt4_S8, S14 ---------------- */

static int build_s4_m2(MatF2 *out) {
    /* F_4 in M_2(F_2): 0, I_2, C_2, C_2^2 */
    static const uint16_t rows[4][2] = {
        {0, 0}, {1, 2}, {2, 3}, {3, 1}
    };
    for (int i = 0; i < 4; i++) {
        memset(&out[i], 0, sizeof(MatF2));
        out[i].m = 2;
        out[i].row[0] = rows[i][0];
        out[i].row[1] = rows[i][1];
    }
    return 4;
}

static int build_odd_witness(int k, MatF2 *out) {
    /* k=2 -> m=3, t=6 (S6); k=3 -> m=5, t=14 (S14) */
    int m = 2 * k - 1;
    int N = (1 << k) - 1;
    uint16_t g[MAXM];
    memset(g, 0, sizeof(g));
    /* Primitive polynomial companion: k=2: x^2+x+1; k=3: x^3+x+1 */
    for (int r = 0; r < k - 1; r++) g[r] = (uint16_t)(1u << (r + 1));
    g[k - 1] = 3u;

    uint16_t powers[16][MAXM];
    memset(powers, 0, sizeof(powers));
    for (int r = 0; r < k; r++) powers[0][r] = (uint16_t)(1u << r);
    for (int i = 1; i < N; i++) mat_mul_small(powers[i - 1], g, powers[i], k);

    uint16_t E1[MAXM], E2[MAXM];
    memset(E1, 0, sizeof(E1));
    memset(E2, 0, sizeof(E2));
    for (int r = 0; r < k - 1; r++) E1[r] = (uint16_t)(1u << r);
    E2[k - 1] = (uint16_t)(1u << (k - 1));

    uint16_t mask_km1 = (uint16_t)((1u << (k - 1)) - 1u);
    int idx = 0;
    for (int i = 0; i < N; i++) {
        uint16_t tmp1[MAXM], tl1[MAXM], tmp2[MAXM], tl2[MAXM];
        mat_mul_small(powers[i], E1, tmp1, k);
        mat_mul_small(tmp1, powers[i], tl1, k);
        mat_mul_small(powers[i], E2, tmp2, k);
        mat_mul_small(tmp2, powers[i], tl2, k);

        MatF2 a1, a2;
        memset(&a1, 0, sizeof(a1));
        memset(&a2, 0, sizeof(a2));
        a1.m = m; a2.m = m;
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

static int build_alt4_s8_m4(MatF2 *out) {
    /* Canonical Alt4_S8 (m=4, t=8): 0 plus F_8^* congruence orbit in Alt_4(F_2) */
    uint16_t P[4] = {1u, 4u, 8u, 6u}; /* diag(1, C(x^3+x+1)) */
    uint16_t PT[4] = {1u, 8u, 2u, 12u};
    /* Wait: compute PT explicitly from P! */
    memset(PT, 0, sizeof(PT));
    for (int r = 0; r < 4; r++)
        for (int c = 0; c < 4; c++)
            if ((P[r] >> c) & 1u) PT[c] |= (uint16_t)(1u << r);

    /* Base invertible alternating 4x4 matrix A0: [[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]] */
    uint16_t A[4] = {2u, 1u, 8u, 4u};
    memset(&out[0], 0, sizeof(MatF2));
    out[0].m = 4;
    for (int k = 1; k < 8; k++) {
        memset(&out[k], 0, sizeof(MatF2));
        out[k].m = 4;
        for (int r = 0; r < 4; r++) out[k].row[r] = A[r];
        uint16_t tmp[4], nxt[4];
        mat_mul_small(P, A, tmp, 4);
        mat_mul_small(tmp, PT, nxt, 4);
        for (int r = 0; r < 4; r++) A[r] = nxt[r];
    }
    return 8;
}

/* ---------------- Minor Vector Space Engine for m = 5, 6, 7 ---------------- */

typedef struct {
    int m;
    int K;
    int nwords;
    int n_masks[MAXM + 1];
    uint16_t masks[MAXM + 1][128];
    int minor_k[MAXK];
    uint16_t minor_rm[MAXK];
    uint16_t minor_cm[MAXK];
    int e0_idx; /* index of the single m x m full-det minor */
} MinorIndex;

static void init_minor_index(MinorIndex *mi, int m) {
    memset(mi, 0, sizeof(*mi));
    mi->m = m;
    int lim = 1 << m;
    for (int mask = 0; mask < lim; mask++) {
        int pc = __builtin_popcount((unsigned)mask);
        mi->masks[pc][mi->n_masks[pc]++] = (uint16_t)mask;
    }
    int idx = 0;
    for (int k = 0; k <= m; k++) {
        for (int ri = 0; ri < mi->n_masks[k]; ri++) {
            for (int ci = 0; ci < mi->n_masks[k]; ci++) {
                mi->minor_k[idx] = k;
                mi->minor_rm[idx] = mi->masks[k][ri];
                mi->minor_cm[idx] = mi->masks[k][ci];
                if (k == m) mi->e0_idx = idx;
                idx++;
            }
        }
    }
    mi->K = idx;
    mi->nwords = (idx + 63) / 64;
}

static void compute_minor_vec(const MinorIndex *mi, const MatF2 *M, uint64_t *vec) {
    memset(vec, 0, sizeof(uint64_t) * (size_t)mi->nwords);
    int m = mi->m;
    int idx = 0;
    for (int k = 0; k <= m; k++) {
        int nm = mi->n_masks[k];
        for (int ri = 0; ri < nm; ri++) {
            uint16_t rm = mi->masks[k][ri];
            int ridx[MAXM], rp = 0;
            for (int r = 0; r < m; r++) if ((rm >> r) & 1u) ridx[rp++] = r;
            for (int ci = 0; ci < nm; ci++) {
                uint16_t cm = mi->masks[k][ci];
                int val = 0;
                if (k == 0) {
                    val = 1;
                } else if (k == 1) {
                    int c0 = __builtin_ctz((unsigned)cm);
                    val = (M->row[ridx[0]] >> c0) & 1u;
                } else {
                    int cidx[MAXM], cp = 0;
                    for (int c = 0; c < m; c++) if ((cm >> c) & 1u) cidx[cp++] = c;
                    uint16_t sub[MAXM];
                    for (int ii = 0; ii < k; ii++) {
                        uint16_t rw = M->row[ridx[ii]];
                        uint16_t out = 0;
                        for (int jj = 0; jj < k; jj++) {
                            if ((rw >> cidx[jj]) & 1u) out |= (uint16_t)(1u << jj);
                        }
                        sub[ii] = out;
                    }
                    val = det_f2_rows(sub, k);
                }
                if (val) vec[idx >> 6] |= (1ULL << (idx & 63));
                idx++;
            }
        }
    }
}

/* Linear basis over F_2^K + randomized ISD / local weight reduction for e0 in span */
typedef struct {
    int K;
    int nwords;
    int rank;
    int piv_col[MAXK];
    uint64_t *basis;      /* rank x nwords */
    int *src_idx;         /* which pool matrix gave each pivot (for tracking) */
} LinBasis;

static void lin_basis_init(LinBasis *lb, int K) {
    lb->K = K;
    lb->nwords = (K + 63) / 64;
    lb->rank = 0;
    lb->basis = (uint64_t *)calloc((size_t)K * (size_t)lb->nwords, sizeof(uint64_t));
    lb->src_idx = (int *)calloc((size_t)K, sizeof(int));
    for (int i = 0; i < K; i++) lb->piv_col[i] = -1;
}

static void lin_basis_free(LinBasis *lb) {
    free(lb->basis);
    free(lb->src_idx);
}

static int lin_basis_insert(LinBasis *lb, const uint64_t *v_in, int src_id) {
    uint64_t v[MAXW];
    memcpy(v, v_in, sizeof(uint64_t) * (size_t)lb->nwords);
    for (int i = 0; i < lb->rank; i++) {
        int pc = lb->piv_col[i];
        if ((v[pc >> 6] >> (pc & 63)) & 1ULL) {
            const uint64_t *b = lb->basis + (size_t)i * (size_t)lb->nwords;
            for (int w = 0; w < lb->nwords; w++) v[w] ^= b[w];
        }
    }
    int pc = -1;
    for (int w = 0; w < lb->nwords; w++) {
        if (v[w]) { pc = (w << 6) + __builtin_ctzll(v[w]); break; }
    }
    if (pc < 0) return 0;
    memcpy(lb->basis + (size_t)lb->rank * (size_t)lb->nwords, v, sizeof(uint64_t) * (size_t)lb->nwords);
    lb->piv_col[lb->rank] = pc;
    lb->src_idx[lb->rank] = src_id;
    lb->rank++;
    return 1;
}

static int lin_basis_contains_e0(const LinBasis *lb, int e0_idx) {
    uint64_t v[MAXW];
    memset(v, 0, sizeof(uint64_t) * (size_t)lb->nwords);
    v[e0_idx >> 6] = 1ULL << (e0_idx & 63);
    for (int i = 0; i < lb->rank; i++) {
        int pc = lb->piv_col[i];
        if ((v[pc >> 6] >> (pc & 63)) & 1ULL) {
            const uint64_t *b = lb->basis + (size_t)i * (size_t)lb->nwords;
            for (int w = 0; w < lb->nwords; w++) v[w] ^= b[w];
        }
    }
    for (int w = 0; w < lb->nwords; w++) if (v[w]) return 0;
    return 1;
}

/* Randomized ISD: shuffle pool columns, build RREF information set, solve for e0, track min weight t */
static int find_min_weight_isd(const MinorIndex *mi, const uint64_t *vecs, int n_vecs, int n_trials) {
    int K = mi->K;
    int nw = mi->nwords;
    int e0 = mi->e0_idx;
    int best_t = 1000000;

    int *perm = (int *)malloc((size_t)n_vecs * sizeof(int));
    uint64_t *B = (uint64_t *)malloc((size_t)K * (size_t)nw * sizeof(uint64_t));
    int *piv = (int *)malloc((size_t)K * sizeof(int));
    /* Track linear combinations over up to 256 pivot rows using bitsets? No, n_vecs <= 2000, track uint8_t coeffs */
    int max_rk = K < n_vecs ? K : n_vecs;
    uint8_t *comb = (uint8_t *)malloc((size_t)max_rk * (size_t)max_rk * sizeof(uint8_t));
    int *chosen = (int *)malloc((size_t)max_rk * sizeof(int));

    for (int tr = 0; tr < n_trials; tr++) {
        for (int i = 0; i < n_vecs; i++) perm[i] = i;
        for (int i = n_vecs - 1; i > 0; i--) {
            int j = (int)(xorshift64() % (uint64_t)(i + 1));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        int rk = 0;
        uint64_t target[MAXW];
        memset(target, 0, sizeof(uint64_t) * (size_t)nw);
        target[e0 >> 6] = 1ULL << (e0 & 63);
        uint8_t t_comb[MAXK];
        memset(t_comb, 0, (size_t)max_rk);

        for (int pi = 0; pi < n_vecs && rk < max_rk; pi++) {
            int id = perm[pi];
            uint64_t v[MAXW];
            memcpy(v, vecs + (size_t)id * (size_t)nw, sizeof(uint64_t) * (size_t)nw);
            uint8_t *c_row = comb + (size_t)rk * (size_t)max_rk;
            memset(c_row, 0, (size_t)max_rk);
            c_row[rk] = 1;
            for (int i = 0; i < rk; i++) {
                int pc = piv[i];
                if ((v[pc >> 6] >> (pc & 63)) & 1ULL) {
                    const uint64_t *bi = B + (size_t)i * (size_t)nw;
                    for (int w = 0; w < nw; w++) v[w] ^= bi[w];
                    const uint8_t *ci = comb + (size_t)i * (size_t)max_rk;
                    for (int j = 0; j < rk; j++) c_row[j] ^= ci[j];
                }
            }
            int pc = -1;
            for (int w = 0; w < nw; w++) {
                if (v[w]) { pc = (w << 6) + __builtin_ctzll(v[w]); break; }
            }
            if (pc < 0) continue;
            memcpy(B + (size_t)rk * (size_t)nw, v, sizeof(uint64_t) * (size_t)nw);
            piv[rk] = pc;
            chosen[rk] = id;
            if ((target[pc >> 6] >> (pc & 63)) & 1ULL) {
                for (int w = 0; w < nw; w++) target[w] ^= v[w];
                for (int j = 0; j <= rk; j++) t_comb[j] ^= c_row[j];
                /* Check if target is now zero! */
                int nz = 0;
                for (int w = 0; w < nw; w++) if (target[w]) { nz = 1; break; }
                if (!nz) {
                    int wt = 0;
                    for (int j = 0; j <= rk; j++) if (t_comb[j]) wt++;
                    if (wt < best_t) best_t = wt;
                    break;
                }
            }
            rk++;
        }
    }
    free(perm); free(B); free(piv); free(comb); free(chosen);
    return (best_t < 1000000) ? best_t : -1;
}

static void eval_hybrid_family(const char *label, const MinorIndex *mi,
                               const MatF2 *pool, int n_pool, int isd_trials) {
    uint64_t *vecs = (uint64_t *)malloc((size_t)n_pool * (size_t)mi->nwords * sizeof(uint64_t));
    LinBasis lb;
    lin_basis_init(&lb, mi->K);
    int det1_cnt = 0;
    for (int i = 0; i < n_pool; i++) {
        uint64_t *v = vecs + (size_t)i * (size_t)mi->nwords;
        compute_minor_vec(mi, &pool[i], v);
        if ((v[mi->e0_idx >> 6] >> (mi->e0_idx & 63)) & 1ULL) det1_cnt++;
        lin_basis_insert(&lb, v, i);
    }
    int e0_ok = lin_basis_contains_e0(&lb, mi->e0_idx);
    int best_t = -1;
    if (e0_ok && isd_trials > 0) {
        best_t = find_min_weight_isd(mi, vecs, n_pool, isd_trials);
    }
    printf("HYBRID label=%s m=%d pool=%d det1=%d rank=%d K=%d e0_in_span=%d min_t_isd=%d\n",
           label, mi->m, n_pool, det1_cnt, lb.rank, mi->K, e0_ok, best_t);
    lin_basis_free(&lb);
    free(vecs);
}

/* Helper: glue block A (m1 x m1) and block D (m2 x m2) with off-diagonal U (m1 x m2) and V (m2 x m1) */
static MatF2 glue_blocks(const MatF2 *A, const MatF2 *D, const uint16_t *U, const uint16_t *V) {
    MatF2 M;
    memset(&M, 0, sizeof(M));
    int m1 = A->m, m2 = D->m;
    M.m = m1 + m2;
    for (int r = 0; r < m1; r++) {
        M.row[r] = (uint16_t)(A->row[r] | (U[r] << m1));
    }
    for (int r = 0; r < m2; r++) {
        M.row[m1 + r] = (uint16_t)(V[r] | (D->row[r] << m1));
    }
    return M;
}

static int add_unique(MatF2 *pool, int n, int max_n, const MatF2 *M) {
    if (n >= max_n) return n;
    for (int i = 0; i < n; i++) {
        if (memcmp(pool[i].row, M->row, sizeof(uint16_t) * (size_t)M->m) == 0) return n;
    }
    pool[n] = *M;
    return n + 1;
}

int main(void) {
    MatF2 S4[4], S6[6], S8[8], S14[14];
    build_s4_m2(S4);
    build_odd_witness(2, S6);
    build_alt4_s8_m4(S8);
    build_odd_witness(3, S14);

    /* Quick self-check of canonical building blocks via minor sums */
    MatF2 S2[2];
    memset(S2, 0, sizeof(S2));
    S2[0].m = 1; S2[1].m = 1; S2[1].row[0] = 1;

    static MinorIndex mi5, mi6, mi7;
    init_minor_index(&mi5, 5);
    init_minor_index(&mi6, 6);
    init_minor_index(&mi7, 7);

    MatF2 *pool = (MatF2 *)malloc(4096 * sizeof(MatF2));
    uint16_t Z[MAXM] = {0};

    /* ================= m = 5 Hybrid Block-Gluing ================= */
    /* 1. Baseline block-diagonal S4 (+) S6 (24 matrices, reducible, t=24) */
    int np = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 6; j++) {
            MatF2 M = glue_blocks(&S4[i], &S6[j], Z, Z);
            np = add_unique(pool, np, 4096, &M);
        }
    eval_hybrid_family("m5_S4_S6_blockdiag", &mi5, pool, np, 40);

    /* 2. Coupled S4 (+) S6 with non-zero rank-1 & dense off-diagonal (U, V) */
    for (int k = 0; k < 400; k++) {
        int i = (int)(xorshift64() % 4u);
        int j = (int)(xorshift64() % 6u);
        uint16_t U[2], V[3];
        for (int r = 0; r < 2; r++) U[r] = (uint16_t)(xorshift64() & 7u);
        for (int r = 0; r < 3; r++) V[r] = (uint16_t)(xorshift64() & 3u);
        MatF2 M = glue_blocks(&S4[i], &S6[j], U, V);
        np = add_unique(pool, np, 4096, &M);
    }
    eval_hybrid_family("m5_S4_S6_coupled_nonzeroA", &mi5, pool, np, 80);

    /* 3. Alt4_S8 (+) S2 border-coupled (with non-zero border vectors u, v) */
    int np2 = 0;
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 2; j++) {
            MatF2 M = glue_blocks(&S8[i], &S2[j], Z, Z);
            np2 = add_unique(pool, np2, 4096, &M);
        }
    eval_hybrid_family("m5_Alt4S8_S2_blockdiag", &mi5, pool, np2, 40);

    for (int k = 0; k < 400; k++) {
        int i = (int)(xorshift64() % 8u);
        int j = (int)(xorshift64() % 2u);
        uint16_t U[4], V[1];
        for (int r = 0; r < 4; r++) U[r] = (uint16_t)(xorshift64() & 1u);
        V[0] = (uint16_t)(xorshift64() & 15u);
        MatF2 M = glue_blocks(&S8[i], &S2[j], U, V);
        np2 = add_unique(pool, np2, 4096, &M);
    }
    eval_hybrid_family("m5_Alt4S8_S2_border_coupled", &mi5, pool, np2, 80);

    /* 4. Non-uniform hybrid mix: (S4+S6 coupled) U (Alt4_S8+S2 coupled) U S14 */
    int np3 = 0;
    for (int i = 0; i < 14; i++) np3 = add_unique(pool, np3, 4096, &S14[i]);
    for (int k = 0; k < 250; k++) {
        uint16_t U[2], V[3];
        for (int r = 0; r < 2; r++) U[r] = (uint16_t)(xorshift64() & 7u);
        for (int r = 0; r < 3; r++) V[r] = (uint16_t)(xorshift64() & 3u);
        MatF2 M = glue_blocks(&S4[xorshift64() % 4u], &S6[xorshift64() % 6u], U, V);
        np3 = add_unique(pool, np3, 4096, &M);
    }
    for (int k = 0; k < 250; k++) {
        uint16_t U[4], V[1];
        for (int r = 0; r < 4; r++) U[r] = (uint16_t)(xorshift64() & 1u);
        V[0] = (uint16_t)(xorshift64() & 15u);
        MatF2 M = glue_blocks(&S8[xorshift64() % 8u], &S2[xorshift64() % 2u], U, V);
        np3 = add_unique(pool, np3, 4096, &M);
    }
    eval_hybrid_family("m5_nonuniform_S4S6_Alt4S8_S14", &mi5, pool, np3, 80);

    /* ================= m = 6 Hybrid Block-Gluing ================= */
    /* 1. S4 (+) Alt4_S8 coupled (2+4 partition) */
    int np6a = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 8; j++) {
            MatF2 M = glue_blocks(&S4[i], &S8[j], Z, Z);
            np6a = add_unique(pool, np6a, 4096, &M);
        }
    eval_hybrid_family("m6_S4_Alt4S8_blockdiag", &mi6, pool, np6a, 10);

    for (int k = 0; k < 1200; k++) {
        uint16_t U[2], V[4];
        for (int r = 0; r < 2; r++) U[r] = (uint16_t)(xorshift64() & 15u);
        for (int r = 0; r < 4; r++) V[r] = (uint16_t)(xorshift64() & 3u);
        MatF2 M = glue_blocks(&S4[xorshift64() % 4u], &S8[xorshift64() % 8u], U, V);
        np6a = add_unique(pool, np6a, 4096, &M);
    }
    eval_hybrid_family("m6_S4_Alt4S8_coupled", &mi6, pool, np6a, 15);

    /* 2. S6 (+) S6 coupled (3+3 partition) */
    int np6b = 0;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
            MatF2 M = glue_blocks(&S6[i], &S6[j], Z, Z);
            np6b = add_unique(pool, np6b, 4096, &M);
        }
    for (int k = 0; k < 1200; k++) {
        uint16_t U[3], V[3];
        for (int r = 0; r < 3; r++) U[r] = (uint16_t)(xorshift64() & 7u);
        for (int r = 0; r < 3; r++) V[r] = (uint16_t)(xorshift64() & 7u);
        MatF2 M = glue_blocks(&S6[xorshift64() % 6u], &S6[xorshift64() % 6u], U, V);
        np6b = add_unique(pool, np6b, 4096, &M);
    }
    eval_hybrid_family("m6_S6_S6_coupled", &mi6, pool, np6b, 15);

    /* 3. S14 (+) S2 border-coupled (5+1 partition) */
    int np6c = 0;
    for (int i = 0; i < 14; i++)
        for (int j = 0; j < 2; j++) {
            MatF2 M = glue_blocks(&S14[i], &S2[j], Z, Z);
            np6c = add_unique(pool, np6c, 4096, &M);
        }
    eval_hybrid_family("m6_S14_S2_blockdiag", &mi6, pool, np6c, 10);

    for (int k = 0; k < 1200; k++) {
        uint16_t U[5], V[1];
        for (int r = 0; r < 5; r++) U[r] = (uint16_t)(xorshift64() & 1u);
        V[0] = (uint16_t)(xorshift64() & 31u);
        MatF2 M = glue_blocks(&S14[xorshift64() % 14u], &S2[xorshift64() % 2u], U, V);
        np6c = add_unique(pool, np6c, 4096, &M);
    }
    eval_hybrid_family("m6_S14_S2_border_coupled", &mi6, pool, np6c, 15);

    /* ================= m = 7 Hybrid Block-Gluing ================= */
    /* 1. S6 (+) Alt4_S8 coupled (3+4 partition) */
    int np7a = 0;
    for (int i = 0; i < 6; i++)
        for (int j = 0; j < 8; j++) {
            MatF2 M = glue_blocks(&S6[i], &S8[j], Z, Z);
            np7a = add_unique(pool, np7a, 4096, &M);
        }
    eval_hybrid_family("m7_S6_Alt4S8_blockdiag", &mi7, pool, np7a, 3);

    for (int k = 0; k < 3600; k++) {
        uint16_t U[3], V[4];
        for (int r = 0; r < 3; r++) U[r] = (uint16_t)(xorshift64() & 15u);
        for (int r = 0; r < 4; r++) V[r] = (uint16_t)(xorshift64() & 7u);
        MatF2 M = glue_blocks(&S6[xorshift64() % 6u], &S8[xorshift64() % 8u], U, V);
        np7a = add_unique(pool, np7a, 4096, &M);
    }
    eval_hybrid_family("m7_S6_Alt4S8_coupled", &mi7, pool, np7a, 0);

    /* 2. S4 (+) S14 coupled (2+5 partition) */
    int np7b = 0;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 14; j++) {
            MatF2 M = glue_blocks(&S4[i], &S14[j], Z, Z);
            np7b = add_unique(pool, np7b, 4096, &M);
        }
    eval_hybrid_family("m7_S4_S14_blockdiag", &mi7, pool, np7b, 3);

    for (int k = 0; k < 3600; k++) {
        uint16_t U[2], V[5];
        for (int r = 0; r < 2; r++) U[r] = (uint16_t)(xorshift64() & 31u);
        for (int r = 0; r < 5; r++) V[r] = (uint16_t)(xorshift64() & 3u);
        MatF2 M = glue_blocks(&S4[xorshift64() % 4u], &S14[xorshift64() % 14u], U, V);
        np7b = add_unique(pool, np7b, 4096, &M);
    }
    eval_hybrid_family("m7_S4_S14_coupled", &mi7, pool, np7b, 0);

    free(pool);
    return 0;
}
