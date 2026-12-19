/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Non-Field Det Leap)
 * CORE_TARGET: Pillar 2(b) -- High-Speed Non-Orbit / Projective / Dual-Code / Low-Rank-Perturbation C99 Exact Search at m=5 (t=12) and m=6 (t=18) via Hierarchical Laplace Minor Evaluation
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x20261217cafe1234ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static inline double rng_double(void) {
    return (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
}

/* ---- Precomputed combination tables for m = 5 and m = 6 ---- */
typedef struct {
    int m;
    int nminors;
    int nwords;
    int nc[7];            /* C(m, k) */
    uint8_t comb[7][20][6];
    int offset[7];        /* starting bit offset for order k */
    /* For Laplace expansion of k-minors along row 0:
     * for each k >= 2, each comb_idx i in 0..C(m,k)-1:
     *   row0 = comb[k][i][0]
     *   rest_row_idx = index of comb[k][i][1..k-1] in comb[k-1]
     *   for each col comb j in 0..C(m,k)-1 and p in 0..k-1:
     *     col_p = comb[k][j][p]
     *     rest_col_idx = index of comb[k][j] \ {col_p} in comb[k-1]
     */
    int rest_row[7][20];
    int rest_col[7][20][6];
} MinorTable;

static int find_comb_idx(const MinorTable *T, int k, const uint8_t *arr) {
    for (int i = 0; i < T->nc[k]; i++) {
        int eq = 1;
        for (int p = 0; p < k; p++) {
            if (T->comb[k][i][p] != arr[p]) { eq = 0; break; }
        }
        if (eq) return i;
    }
    return -1;
}

static void init_minor_table(MinorTable *T, int m) {
    memset(T, 0, sizeof(*T));
    T->m = m;
    int off = 0;
    for (int k = 0; k <= m; k++) {
        T->offset[k] = off;
        if (k == 0) {
            T->nc[0] = 1;
            off += 1;
            continue;
        }
        int c[6];
        for (int i = 0; i < k; i++) c[i] = i;
        int cnt = 0;
        while (1) {
            for (int i = 0; i < k; i++) T->comb[k][cnt][i] = (uint8_t)c[i];
            cnt++;
            int p = k - 1;
            while (p >= 0 && c[p] == m - k + p) p--;
            if (p < 0) break;
            c[p]++;
            for (int i = p + 1; i < k; i++) c[i] = c[i - 1] + 1;
        }
        T->nc[k] = cnt;
        off += cnt * cnt;
    }
    T->nminors = off;
    T->nwords = (off + 63) >> 6;

    for (int k = 2; k <= m; k++) {
        for (int i = 0; i < T->nc[k]; i++) {
            uint8_t sub[6];
            for (int p = 1; p < k; p++) sub[p - 1] = T->comb[k][i][p];
            T->rest_row[k][i] = find_comb_idx(T, k - 1, sub);
        }
        for (int j = 0; j < T->nc[k]; j++) {
            for (int p = 0; p < k; p++) {
                uint8_t sub[6];
                int q = 0;
                for (int u = 0; u < k; u++) if (u != p) sub[q++] = T->comb[k][j][u];
                T->rest_col[k][j][p] = find_comb_idx(T, k - 1, sub);
            }
        }
    }
}

/* Hierarchical Laplace computation of ALL minors of an m x m matrix (m=5 or 6) */
static void compute_all_minors_fast(const MinorTable *T, const uint8_t *rows, uint64_t *vec) {
    int m = T->m;
    uint8_t d[7][400]; /* d[k][i * nc[k] + j] in {0, 1} */
    for (int w = 0; w < T->nwords; w++) vec[w] = 0ULL;

    /* k = 0 */
    vec[0] |= 1ULL;

    /* k = 1 */
    int bit = 1;
    for (int i = 0; i < m; i++) {
        uint8_t r = rows[i];
        for (int j = 0; j < m; j++) {
            uint8_t v = (uint8_t)((r >> j) & 1u);
            d[1][i * m + j] = v;
            if (v) vec[bit >> 6] |= (1ULL << (bit & 63));
            bit++;
        }
    }

    /* k = 2 .. m via Laplace along row 0 */
    for (int k = 2; k <= m; k++) {
        int nck = T->nc[k];
        int nck1 = T->nc[k - 1];
        for (int i = 0; i < nck; i++) {
            uint8_t r0 = rows[T->comb[k][i][0]];
            int rr = T->rest_row[k][i] * nck1;
            for (int j = 0; j < nck; j++) {
                uint8_t acc = 0;
                for (int p = 0; p < k; p++) {
                    if ((r0 >> T->comb[k][j][p]) & 1u) {
                        acc ^= d[k - 1][rr + T->rest_col[k][j][p]];
                    }
                }
                d[k][i * nck + j] = acc;
                if (acc) vec[bit >> 6] |= (1ULL << (bit & 63));
                bit++;
            }
        }
    }
}

static inline int popcount_vec(const uint64_t *v, int nwords) {
    int s = 0;
    for (int i = 0; i < nwords; i++) s += __builtin_popcountll(v[i]);
    return s;
}

static int det_f2_u8(const uint8_t *rows, int m) {
    uint8_t a[6];
    for (int i = 0; i < m; i++) a[i] = rows[i];
    for (int c = 0; c < m; c++) {
        uint8_t bit = (uint8_t)(1u << c);
        int piv = -1;
        for (int r = c; r < m; r++) if (a[r] & bit) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != c) { uint8_t t = a[c]; a[c] = a[piv]; a[piv] = t; }
        uint8_t pv = a[c];
        for (int r = c + 1; r < m; r++) if (a[r] & bit) a[r] ^= pv;
    }
    return 1;
}

/* ---- Known S14 (m=5, t=14) and S20 (m=6, t=20) witnesses ---- */
static const uint32_t S14_HEX[14] = {
    0x0110133u, 0x022700au, 0x041b360u, 0x033797eu, 0x063c7eeu, 0x072ca5du, 0x050b694u,
    0x0111df0u, 0x02274adu, 0x041a321u, 0x033611au, 0x063d308u, 0x072c278u, 0x050ba16u
};

static void mat_mul_3(const uint8_t A[3], const uint8_t B[3], uint8_t C[3]) {
    for (int r = 0; r < 3; r++) {
        uint8_t row = 0;
        for (int c = 0; c < 3; c++) {
            int v = 0;
            for (int t = 0; t < 3; t++) v ^= ((A[r] >> t) & 1) & ((B[t] >> c) & 1);
            if (v) row |= (uint8_t)(1u << c);
        }
        C[r] = row;
    }
}

static void build_S20(uint8_t S20[20][6]) {
    /* Exact Frobenius-Schur S20 = 2*(2^3 - 1) + S6 */
    uint8_t g[3] = {2, 4, 3}; /* x^3 + x + 1 */
    uint8_t pow3[7][3];
    pow3[0][0] = 1; pow3[0][1] = 2; pow3[0][2] = 4;
    for (int i = 1; i < 7; i++) mat_mul_3(pow3[i - 1], g, pow3[i]);

    int idx = 0;
    for (int i = 0; i < 7; i++) {
        int i2 = (2 * i) % 7;
        for (int r = 0; r < 3; r++) {
            uint8_t yr = (uint8_t)(pow3[i][r] << 3);
            S20[idx][r]     = yr;
            S20[idx][3 + r] = pow3[i][r];
            S20[idx + 1][r]     = (uint8_t)(pow3[i2][r] | yr);
            S20[idx + 1][3 + r] = pow3[i][r];
        }
        idx += 2;
    }
    /* S6 exact */
    const uint8_t P2[3][2] = { {1, 2}, {2, 3}, {3, 1} };
    uint8_t S6[6][3];
    for (int i = 0; i < 3; i++) {
        uint8_t tl1[2] = {0, 0}, tl2[2] = {0, 0};
        for (int r = 0; r < 2; r++) {
            if (P2[i][r] & 1u) tl1[r] = P2[i][0];
            if (P2[i][r] & 2u) tl2[r] = P2[i][1];
        }
        for (int r = 0; r < 2; r++) {
            uint8_t tr = (uint8_t)((P2[i][r] & 1u) << 2);
            S6[2 * i][r]     = (uint8_t)(tl1[r] | tr);
            S6[2 * i + 1][r] = (uint8_t)(tl2[r] | tr);
        }
        S6[2 * i][2]     = P2[i][0];
        S6[2 * i + 1][2] = P2[i][0];
    }
    for (int i = 0; i < 6; i++) {
        for (int r = 0; r < 3; r++) {
            S20[idx][r]     = S6[i][r];
            S20[idx][3 + r] = (uint8_t)(1u << (3 + r));
        }
        idx++;
    }
}

static void add_rank1(uint8_t *M, int m, uint8_t u, uint8_t v) {
    for (int r = 0; r < m; r++) {
        if ((u >> r) & 1u) M[r] ^= v;
    }
}

/* Run non-orbit SA + steepest-descent search for (m, t) */
typedef struct {
    int best_viol;
    int best_k_viol[7];
    uint8_t best_mats[20][6];
    long long total_evals;
    int restarts;
} SearchResult;

static void run_nonorbit_search(const MinorTable *T, int t, int n_restarts, int steps_per_restart,
                                int init_mode, const uint8_t seed_pool[20][6], int seed_pool_size,
                                SearchResult *out) {
    int m = T->m;
    int nw = T->nwords;
    uint8_t mask_m = (uint8_t)((1u << m) - 1u);

    uint64_t target[16];
    memset(target, 0, sizeof(target));
    int det_bit = T->nminors - 1;
    target[det_bit >> 6] |= (1ULL << (det_bit & 63));

    out->best_viol = 999999;
    out->total_evals = 0;
    out->restarts = n_restarts;

    for (int rst = 0; rst < n_restarts; rst++) {
        uint8_t A[20][6];
        uint64_t V[20][16];
        uint64_t R[16];
        memset(A, 0, sizeof(A));

        if (init_mode == 0) {
            /* Non-orbit rank-2 / rank-3 chain with zero sum */
            for (int i = 0; i < t - 1; i++) {
                if (i == 0) {
                    for (int r = 0; r < m; r++) A[0][r] = 0;
                } else {
                    for (int r = 0; r < m; r++) A[i][r] = A[i - 1][r];
                    int rk = 2 + (int)(xorshift64() & 1u);
                    for (int q = 0; q < rk; q++) {
                        uint8_t u = (uint8_t)(1 + (xorshift64() % mask_m));
                        uint8_t v = (uint8_t)(1 + (xorshift64() % mask_m));
                        add_rank1(A[i], m, u, v);
                    }
                }
            }
            for (int r = 0; r < m; r++) {
                uint8_t s = 0;
                for (int i = 0; i < t - 1; i++) s ^= A[i][r];
                A[t - 1][r] = s;
            }
        } else if (init_mode == 1) {
            /* Projective / dual-code seed: rank-2/3 combinations from random projective basis */
            uint8_t basis[8][6];
            for (int b = 0; b < 8; b++) {
                for (int r = 0; r < m; r++) basis[b][r] = (uint8_t)(xorshift64() & mask_m);
            }
            for (int i = 0; i < t - 1; i++) {
                uint8_t code = (uint8_t)(xorshift64() & 0xFFu);
                for (int b = 0; b < 8; b++) {
                    if ((code >> b) & 1u) {
                        for (int r = 0; r < m; r++) A[i][r] ^= basis[b][r];
                    }
                }
                /* Add non-orbit rank-1 perturbation */
                uint8_t u = (uint8_t)(1 + (xorshift64() % mask_m));
                uint8_t v = (uint8_t)(1 + (xorshift64() % mask_m));
                add_rank1(A[i], m, u, v);
            }
            for (int r = 0; r < m; r++) {
                uint8_t s = 0;
                for (int i = 0; i < t - 1; i++) s ^= A[i][r];
                A[t - 1][r] = s;
            }
        } else {
            /* Perturbed drop-2 from S14 or S20 seed pool */
            int drop1 = (int)(xorshift64() % (uint64_t)seed_pool_size);
            int drop2 = (int)(xorshift64() % (uint64_t)(seed_pool_size - 1));
            if (drop2 >= drop1) drop2++;
            int idx = 0;
            for (int i = 0; i < seed_pool_size; i++) {
                if (i == drop1 || i == drop2) continue;
                for (int r = 0; r < m; r++) A[idx][r] = seed_pool[i][r];
                idx++;
            }
            /* Apply 2..6 random non-orbit rank-1 perturbations */
            int npert = 2 + (int)(xorshift64() % 5);
            for (int p = 0; p < npert; p++) {
                int i = (int)(xorshift64() % (uint64_t)t);
                uint8_t u = (uint8_t)(1 + (xorshift64() % mask_m));
                uint8_t v = (uint8_t)(1 + (xorshift64() % mask_m));
                add_rank1(A[i], m, u, v);
            }
        }

        for (int w = 0; w < nw; w++) R[w] = target[w];
        for (int i = 0; i < t; i++) {
            compute_all_minors_fast(T, A[i], V[i]);
            for (int w = 0; w < nw; w++) R[w] ^= V[i][w];
        }
        int cur_viol = popcount_vec(R, nw);
        out->total_evals++;

        double T_start = (m == 5) ? 4.5 : 8.0;
        double T_end = 0.25;
        double decay = pow(T_end / T_start, 1.0 / (double)steps_per_restart);
        double temp = T_start;

        for (int step = 0; step < steps_per_restart; step++) {
            int move_type = (int)(xorshift64() % 10);
            if (move_type < 4) {
                /* Single-bit flip in A[i] */
                int i = (int)(xorshift64() % (uint64_t)t);
                int r = (int)(xorshift64() % (uint64_t)m);
                int c = (int)(xorshift64() % (uint64_t)m);
                uint8_t bit = (uint8_t)(1u << c);
                A[i][r] ^= bit;
                uint64_t Vnew[16];
                compute_all_minors_fast(T, A[i], Vnew);
                uint64_t Rnew[16];
                for (int w = 0; w < nw; w++) Rnew[w] = R[w] ^ V[i][w] ^ Vnew[w];
                int new_viol = popcount_vec(Rnew, nw);
                out->total_evals++;
                int diff = new_viol - cur_viol;
                if (diff <= 0 || rng_double() < exp(-(double)diff / temp)) {
                    for (int w = 0; w < nw; w++) { V[i][w] = Vnew[w]; R[w] = Rnew[w]; }
                    cur_viol = new_viol;
                } else {
                    A[i][r] ^= bit;
                }
            } else if (move_type < 7) {
                /* Rank-1 perturbation on single A[i] */
                int i = (int)(xorshift64() % (uint64_t)t);
                uint8_t u = (uint8_t)(1 + (xorshift64() % mask_m));
                uint8_t v = (uint8_t)(1 + (xorshift64() % mask_m));
                add_rank1(A[i], m, u, v);
                uint64_t Vnew[16];
                compute_all_minors_fast(T, A[i], Vnew);
                uint64_t Rnew[16];
                for (int w = 0; w < nw; w++) Rnew[w] = R[w] ^ V[i][w] ^ Vnew[w];
                int new_viol = popcount_vec(Rnew, nw);
                out->total_evals++;
                int diff = new_viol - cur_viol;
                if (diff <= 0 || rng_double() < exp(-(double)diff / temp)) {
                    for (int w = 0; w < nw; w++) { V[i][w] = Vnew[w]; R[w] = Rnew[w]; }
                    cur_viol = new_viol;
                } else {
                    add_rank1(A[i], m, u, v);
                }
            } else {
                /* Paired rank-1 perturbation on (A[i], A[j]) preserving sum A_k = 0! */
                int i = (int)(xorshift64() % (uint64_t)t);
                int j = (int)(xorshift64() % (uint64_t)(t - 1));
                if (j >= i) j++;
                uint8_t u = (uint8_t)(1 + (xorshift64() % mask_m));
                uint8_t v = (uint8_t)(1 + (xorshift64() % mask_m));
                add_rank1(A[i], m, u, v);
                add_rank1(A[j], m, u, v);
                uint64_t Vi[16], Vj[16], Rnew[16];
                compute_all_minors_fast(T, A[i], Vi);
                compute_all_minors_fast(T, A[j], Vj);
                for (int w = 0; w < nw; w++) Rnew[w] = R[w] ^ V[i][w] ^ V[j][w] ^ Vi[w] ^ Vj[w];
                int new_viol = popcount_vec(Rnew, nw);
                out->total_evals += 2;
                int diff = new_viol - cur_viol;
                if (diff <= 0 || rng_double() < exp(-(double)diff / temp)) {
                    for (int w = 0; w < nw; w++) { V[i][w] = Vi[w]; V[j][w] = Vj[w]; R[w] = Rnew[w]; }
                    cur_viol = new_viol;
                } else {
                    add_rank1(A[i], m, u, v);
                    add_rank1(A[j], m, u, v);
                }
            }

            if (cur_viol < out->best_viol) {
                out->best_viol = cur_viol;
                for (int i = 0; i < t; i++)
                    for (int r = 0; r < m; r++) out->best_mats[i][r] = A[i][r];
                /* Record per-k violations */
                for (int k = 0; k <= m; k++) {
                    int off = T->offset[k];
                    int cnt = T->nc[k] * T->nc[k];
                    int vk = 0;
                    for (int b = off; b < off + cnt; b++) {
                        if ((R[b >> 6] >> (b & 63)) & 1ULL) vk++;
                    }
                    out->best_k_viol[k] = vk;
                }
                if (cur_viol == 0) return;
            }
            temp *= decay;
        }
    }
}


/* Cold non-orbit local descent from every unmelted drop-2 subset of S14 (m=5) or S20 (m=6) */
static void run_cold_drop2_descent(const MinorTable *T, const uint8_t pool[20][6], int pool_size,
                                   int steps_per_pair, SearchResult *out) {
    int m = T->m;
    int t = pool_size - 2;
    int nw = T->nwords;
    uint8_t mask_m = (uint8_t)((1u << m) - 1u);

    uint64_t target[16];
    memset(target, 0, sizeof(target));
    int det_bit = T->nminors - 1;
    target[det_bit >> 6] |= (1ULL << (det_bit & 63));

    out->best_viol = 999999;
    out->total_evals = 0;
    out->restarts = 0;

    int best_init = 999999;
    for (int d1 = 0; d1 < pool_size; d1++) {
        for (int d2 = d1 + 1; d2 < pool_size; d2++) {
            uint8_t A[20][6];
            uint64_t V[20][16], R[16];
            int idx = 0;
            for (int i = 0; i < pool_size; i++) {
                if (i == d1 || i == d2) continue;
                for (int r = 0; r < m; r++) A[idx][r] = pool[i][r];
                idx++;
            }
            for (int w = 0; w < nw; w++) R[w] = target[w];
            for (int i = 0; i < t; i++) {
                compute_all_minors_fast(T, A[i], V[i]);
                for (int w = 0; w < nw; w++) R[w] ^= V[i][w];
            }
            int cur_viol = popcount_vec(R, nw);
            if (cur_viol < best_init) best_init = cur_viol;
            out->total_evals++;
            out->restarts++;

            double T_start = 1.2, T_end = 0.08;
            double decay = pow(T_end / T_start, 1.0 / (double)steps_per_pair);
            double temp = T_start;

            for (int step = 0; step < steps_per_pair; step++) {
                int mt = (int)(xorshift64() % 3);
                if (mt == 0) {
                    int i = (int)(xorshift64() % (uint64_t)t);
                    int r = (int)(xorshift64() % (uint64_t)m);
                    int c = (int)(xorshift64() % (uint64_t)m);
                    uint8_t bit = (uint8_t)(1u << c);
                    A[i][r] ^= bit;
                    uint64_t Vnew[16], Rnew[16];
                    compute_all_minors_fast(T, A[i], Vnew);
                    for (int w = 0; w < nw; w++) Rnew[w] = R[w] ^ V[i][w] ^ Vnew[w];
                    int nv = popcount_vec(Rnew, nw);
                    out->total_evals++;
                    int diff = nv - cur_viol;
                    if (diff <= 0 || rng_double() < exp(-(double)diff / temp)) {
                        for (int w = 0; w < nw; w++) { V[i][w] = Vnew[w]; R[w] = Rnew[w]; }
                        cur_viol = nv;
                    } else {
                        A[i][r] ^= bit;
                    }
                } else if (mt == 1) {
                    int i = (int)(xorshift64() % (uint64_t)t);
                    uint8_t u = (uint8_t)(1 + (xorshift64() % mask_m));
                    uint8_t v = (uint8_t)(1 + (xorshift64() % mask_m));
                    add_rank1(A[i], m, u, v);
                    uint64_t Vnew[16], Rnew[16];
                    compute_all_minors_fast(T, A[i], Vnew);
                    for (int w = 0; w < nw; w++) Rnew[w] = R[w] ^ V[i][w] ^ Vnew[w];
                    int nv = popcount_vec(Rnew, nw);
                    out->total_evals++;
                    int diff = nv - cur_viol;
                    if (diff <= 0 || rng_double() < exp(-(double)diff / temp)) {
                        for (int w = 0; w < nw; w++) { V[i][w] = Vnew[w]; R[w] = Rnew[w]; }
                        cur_viol = nv;
                    } else {
                        add_rank1(A[i], m, u, v);
                    }
                } else {
                    int i = (int)(xorshift64() % (uint64_t)t);
                    int j = (int)(xorshift64() % (uint64_t)(t - 1));
                    if (j >= i) j++;
                    uint8_t u = (uint8_t)(1 + (xorshift64() % mask_m));
                    uint8_t v = (uint8_t)(1 + (xorshift64() % mask_m));
                    add_rank1(A[i], m, u, v);
                    add_rank1(A[j], m, u, v);
                    uint64_t Vi[16], Vj[16], Rnew[16];
                    compute_all_minors_fast(T, A[i], Vi);
                    compute_all_minors_fast(T, A[j], Vj);
                    for (int w = 0; w < nw; w++) Rnew[w] = R[w] ^ V[i][w] ^ V[j][w] ^ Vi[w] ^ Vj[w];
                    int nv = popcount_vec(Rnew, nw);
                    out->total_evals += 2;
                    int diff = nv - cur_viol;
                    if (diff <= 0 || rng_double() < exp(-(double)diff / temp)) {
                        for (int w = 0; w < nw; w++) { V[i][w] = Vi[w]; V[j][w] = Vj[w]; R[w] = Rnew[w]; }
                        cur_viol = nv;
                    } else {
                        add_rank1(A[i], m, u, v);
                        add_rank1(A[j], m, u, v);
                    }
                }
                if (cur_viol < out->best_viol) {
                    out->best_viol = cur_viol;
                    for (int i = 0; i < t; i++)
                        for (int r = 0; r < m; r++) out->best_mats[i][r] = A[i][r];
                    for (int k = 0; k <= m; k++) {
                        int off = T->offset[k];
                        int cnt = T->nc[k] * T->nc[k];
                        int vk = 0;
                        for (int b = off; b < off + cnt; b++) {
                            if ((R[b >> 6] >> (b & 63)) & 1ULL) vk++;
                        }
                        out->best_k_viol[k] = vk;
                    }
                    if (cur_viol == 0) return;
                }
                temp *= decay;
            }
        }
    }
    printf("    (best unmelted drop-2 init_viol=%d across all %d pairs)\n", best_init, out->restarts);
}

int main(void) {
    MinorTable T5, T6;
    init_minor_table(&T5, 5);
    init_minor_table(&T6, 6);

    /* Verify S14 and S20 with our fast hierarchical Laplace evaluator */
    uint8_t S14[20][6], S20[20][6];
    memset(S14, 0, sizeof(S14));
    memset(S20, 0, sizeof(S20));
    for (int i = 0; i < 14; i++) {
        for (int r = 0; r < 5; r++) S14[i][r] = (uint8_t)((S14_HEX[i] >> (5 * r)) & 31u);
    }
    build_S20(S20);

    {
        uint64_t R5[16] = {0}, V[16];
        R5[(T5.nminors - 1) >> 6] |= (1ULL << ((T5.nminors - 1) & 63));
        for (int i = 0; i < 14; i++) {
            compute_all_minors_fast(&T5, S14[i], V);
            for (int w = 0; w < T5.nwords; w++) R5[w] ^= V[w];
        }
        uint64_t R6[16] = {0};
        R6[(T6.nminors - 1) >> 6] |= (1ULL << ((T6.nminors - 1) & 63));
        for (int i = 0; i < 20; i++) {
            compute_all_minors_fast(&T6, S20[i], V);
            for (int w = 0; w < T6.nwords; w++) R6[w] ^= V[w];
        }
        printf("=== 0. FAST LAPLACE EVALUATOR SELF-CHECK ===\n");
        printf("S14 (m=5, t=14): %d/%d violations\n", popcount_vec(R5, T5.nwords), T5.nminors);
        printf("S20 (m=6, t=20): %d/%d violations\n\n", popcount_vec(R6, T6.nwords), T6.nminors);
    }

    /* 1. m = 5, t = 12 Non-Orbit Searches */
    printf("=== 1. NON-ORBIT EXACT SEARCH AT m=5, t=12 (252 MINORS) ===\n");
    const char *m5_names[3] = {"Rank-2/3 Chain", "Projective/Dual-Code", "S14-Perturbed Drop-2"};
    int m5_overall_best = 999999;
    uint8_t m5_best_mats[20][6];
    for (int mode = 0; mode < 3; mode++) {
        SearchResult res;
        run_nonorbit_search(&T5, 12, 12, 80000, mode, S14, 14, &res);
        printf("  %-22s: best_viol=%3d/252 | by k: k0=%d k1=%d k2=%d k3=%d k4=%d k5=%d | evals=%lld\n",
               m5_names[mode], res.best_viol,
               res.best_k_viol[0], res.best_k_viol[1], res.best_k_viol[2],
               res.best_k_viol[3], res.best_k_viol[4], res.best_k_viol[5], res.total_evals);
        if (res.best_viol < m5_overall_best) {
            m5_overall_best = res.best_viol;
            memcpy(m5_best_mats, res.best_mats, sizeof(m5_best_mats));
        }
    }
    {
        SearchResult res;
        run_cold_drop2_descent(&T5, S14, 14, 12000, &res);
        printf("  %-22s: best_viol=%3d/252 | by k: k0=%d k1=%d k2=%d k3=%d k4=%d k5=%d | evals=%lld\n",
               "S14 Cold All-91 Drop2", res.best_viol,
               res.best_k_viol[0], res.best_k_viol[1], res.best_k_viol[2],
               res.best_k_viol[3], res.best_k_viol[4], res.best_k_viol[5], res.total_evals);
        if (res.best_viol < m5_overall_best) {
            m5_overall_best = res.best_viol;
            memcpy(m5_best_mats, res.best_mats, sizeof(m5_best_mats));
        }
    }
    if (m5_overall_best == 0) {
        printf("  *** BREAKTHROUGH: NEW m=5, t=12 WITNESS FOUND! Verifying 1,000,000 random B... ***\n");
        int fails = 0;
        for (int s = 0; s < 1000000; s++) {
            uint8_t B[5];
            uint64_t r = xorshift64();
            for (int i = 0; i < 5; i++) B[i] = (uint8_t)((r >> (5 * i)) & 31u);
            int p = 0;
            for (int t = 0; t < 12; t++) {
                uint8_t X[5];
                for (int i = 0; i < 5; i++) X[i] = m5_best_mats[t][i] ^ B[i];
                p ^= det_f2_u8(X, 5);
            }
            if (p != 1) fails++;
        }
        printf("  1,000,000 random B fails: %d\n", fails);
        for (int i = 0; i < 12; i++) {
            uint32_t h = 0;
            for (int r = 0; r < 5; r++) h |= ((uint32_t)m5_best_mats[i][r] << (5 * r));
            printf("    A[%2d] = 0x%07x\n", i, h);
        }
    }

    /* 2. m = 6, t = 18 Non-Orbit Searches */
    printf("\n=== 2. NON-ORBIT EXACT SEARCH AT m=6, t=18 (924 MINORS) ===\n");
    const char *m6_names[3] = {"Rank-2/3 Chain", "Projective/Dual-Code", "S20-Perturbed Drop-2"};
    int m6_overall_best = 999999;
    uint8_t m6_best_mats[20][6];
    for (int mode = 0; mode < 3; mode++) {
        SearchResult res;
        run_nonorbit_search(&T6, 18, 6, 40000, mode, S20, 20, &res);
        printf("  %-22s: best_viol=%3d/924 | by k: k0=%d k1=%d k2=%d k3=%d k4=%d k5=%d k6=%d | evals=%lld\n",
               m6_names[mode], res.best_viol,
               res.best_k_viol[0], res.best_k_viol[1], res.best_k_viol[2],
               res.best_k_viol[3], res.best_k_viol[4], res.best_k_viol[5], res.best_k_viol[6], res.total_evals);
        if (res.best_viol < m6_overall_best) {
            m6_overall_best = res.best_viol;
            memcpy(m6_best_mats, res.best_mats, sizeof(m6_best_mats));
        }
    }
    {
        SearchResult res;
        run_cold_drop2_descent(&T6, S20, 20, 4000, &res);
        printf("  %-22s: best_viol=%3d/924 | by k: k0=%d k1=%d k2=%d k3=%d k4=%d k5=%d k6=%d | evals=%lld\n",
               "S20 Cold All-190 Drop2", res.best_viol,
               res.best_k_viol[0], res.best_k_viol[1], res.best_k_viol[2],
               res.best_k_viol[3], res.best_k_viol[4], res.best_k_viol[5], res.best_k_viol[6], res.total_evals);
        if (res.best_viol < m6_overall_best) {
            m6_overall_best = res.best_viol;
            memcpy(m6_best_mats, res.best_mats, sizeof(m6_best_mats));
        }
    }
    if (m6_overall_best == 0) {
        printf("  *** BREAKTHROUGH: NEW m=6, t=18 WITNESS FOUND! Verifying 1,000,000 random B... ***\n");
        int fails = 0;
        for (int s = 0; s < 1000000; s++) {
            uint8_t B[6];
            uint64_t r = xorshift64();
            for (int i = 0; i < 6; i++) B[i] = (uint8_t)((r >> (6 * i)) & 63u);
            int p = 0;
            for (int t = 0; t < 18; t++) {
                uint8_t X[6];
                for (int i = 0; i < 6; i++) X[i] = m6_best_mats[t][i] ^ B[i];
                p ^= det_f2_u8(X, 6);
            }
            if (p != 1) fails++;
        }
        printf("  1,000,000 random B fails: %d\n", fails);
        for (int i = 0; i < 18; i++) {
            uint64_t h = 0;
            for (int r = 0; r < 6; r++) h |= ((uint64_t)m6_best_mats[i][r] << (6 * r));
            printf("    A[%2d] = 0x%09llx\n", i, (unsigned long long)h);
        }
    }
    return 0;
}
