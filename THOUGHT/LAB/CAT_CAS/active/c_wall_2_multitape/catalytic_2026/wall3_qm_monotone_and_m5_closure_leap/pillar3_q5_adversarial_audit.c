/*
 * MOONSHOT_BRANCH: c_wall_3_f2_det_treeeval
 * CORE_TARGET: C-Wall 3 (F2 Determinant-Sum TreeEval / Adaptive Catalysis)
 * BRANCH_STATUS: OPEN
 *
 * Pillar 3 -- Bit-Sliced C99 Adversarial 5th-Moment Stress Test for
 * Q5_opt20(a) = (a-3)(a-5)(a-7)(a-13)(3a-41) (at t=20) and
 * Q5_shift(a) = (a-3)(a-5)(a-7)(a-13)(a-15) (at t=18) Across m = 5, 6, 7, 8:
 *   3A. 64-way bit-sliced GF(2) Gaussian elimination (self-verified against
 *       scalar elimination at startup).
 *   3B. High-precision (1,024,000 samples) audit of 10 structured adversarial
 *       5-tuple families (rank-1 common-u aff3/aff4, mixed rank-1, diagonal,
 *       singular Kronecker + rank-1, Jordan + rank-1, companion field F_{2^m},
 *       companion 2-plane+1, C(x^2+x+1) blocks, random full-rank).
 *   3C. Multi-restart Common-Random-Numbers (CRN) Simulated Annealing (SA)
 *       directly maximizing E[Q5_opt20] at t=20 and E[Q5_shift] at t=18 over
 *       arbitrary 5-tuples (0, D1, D2, D3, D4) in M_m(F_2), followed by
 *       independent 2,048,000-sample unbiased re-evaluation of the global
 *       SA maximizers.
 *
 * Date: 2026-12-17
 */

#include <math.h>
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

static int scalar_det(const uint8_t rows_in[8], int m) {
    uint8_t r[8];
    for (int i = 0; i < m; i++) r[i] = rows_in[i];
    int rk = 0;
    for (int c = 0; c < m && rk < m; c++) {
        int piv = -1;
        for (int i = rk; i < m; i++) if ((r[i] >> c) & 1u) { piv = i; break; }
        if (piv < 0) return 0;
        uint8_t t = r[rk]; r[rk] = r[piv]; r[piv] = t;
        for (int i = rk + 1; i < m; i++) if ((r[i] >> c) & 1u) r[i] ^= r[rk];
        rk++;
    }
    return rk == m;
}

/* 64-way bit-sliced determinant over F_2 for m <= 8.
 * A[r][c] holds bit (r, c) for 64 matrices simultaneously. Modifies A in place. */
static uint64_t det64_bitsliced(uint64_t A[8][8], int m) {
    uint64_t alive = ~0ULL;
    for (int col = 0; col < m; col++) {
        uint64_t piv_found = 0ULL;
        for (int r = col; r < m; r++) {
            uint64_t need = A[r][col] & ~piv_found;
            if (need && r > col) {
                for (int c = col; c < m; c++) {
                    uint64_t diff = (A[col][c] ^ A[r][c]) & need;
                    A[col][c] ^= diff;
                    A[r][c] ^= diff;
                }
            }
            piv_found |= need;
        }
        alive &= piv_found;
        if (!alive) return 0ULL;
        for (int r = col + 1; r < m; r++) {
            uint64_t elim = A[r][col] & alive;
            if (elim) {
                for (int c = col + 1; c < m; c++) {
                    A[r][c] ^= (A[col][c] & elim);
                }
            }
        }
    }
    return alive;
}

static void self_test_bitsliced(void) {
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int m = 5; m <= 8; m++) {
        for (int batch = 0; batch < 100; batch++) {
            uint64_t A[8][8];
            uint64_t expected = 0ULL;
            for (int r = 0; r < m; r++)
                for (int c = 0; c < m; c++)
                    A[r][c] = xorshift64(&rng);
            for (int lane = 0; lane < 64; lane++) {
                uint8_t mat[8] = {0};
                for (int r = 0; r < m; r++)
                    for (int c = 0; c < m; c++)
                        if ((A[r][c] >> lane) & 1ULL) mat[r] |= (uint8_t)(1u << c);
                if (scalar_det(mat, m)) expected |= (1ULL << lane);
            }
            uint64_t got = det64_bitsliced(A, m);
            if (got != expected) {
                fprintf(stderr, "SELF_TEST_FAIL m=%d batch=%d\n", m, batch);
                exit(1);
            }
        }
    }
    printf("SELFTEST_BITSLICED pass=1 batches=400\n");
}

/* Falling-factorial coefficients:
 * Q5_shift(a) = (a-3)(a-5)(a-7)(a-13)(a-15)
 * Q5_opt20(a) = (a-3)(a-5)(a-7)(a-13)(3a-41) */
static const double FF_SHIFT[6] = {-20475.0, 12411.0, -3246.0, 453.0, -33.0, 1.0};
static const double FF_OPT20[6] = {-55965.0, 34077.0, -8982.0, 1271.0, -95.0, 3.0};

/* Exact asymptotic c_inf = prod_{j>=1} (1 - 2^{-j}) */
static double c_inf_val(void) {
    double p = 1.0;
    for (int j = 1; j <= 60; j++) p *= (1.0 - ldexp(1.0, -j));
    return p;
}

static double eval_poly_from_P(const double ff[6], int t, const double P[6]) {
    double tot = 0.0, tf = 1.0;
    for (int k = 0; k <= 5; k++) {
        if (k > 0) tf *= (double)(t - k + 1);
        tot += ff[k] * tf * P[k];
    }
    return tot;
}

typedef struct {
    uint8_t D[5][8]; /* D[0] = 0, D[1..4] are m x m matrices */
} Tuple5;

static int tuple5_distinct(const Tuple5 *T, int m) {
    for (int i = 0; i < 5; i++) {
        for (int j = i + 1; j < 5; j++) {
            int same = 1;
            for (int r = 0; r < m; r++) {
                if (T->D[i][r] != T->D[j][r]) { same = 0; break; }
            }
            if (same) return 0;
        }
    }
    return 1;
}

/* Evaluate exact symmetrized P_0..P_5 on n_batches * 64 bit-sliced matrices.
 * If pregen_X != NULL, uses those CRN batches; otherwise generates fresh from rng. */
static void eval_tuple5_bitsliced(const Tuple5 *T, int m, int n_batches,
                                  const uint64_t (*pregen_X)[8][8],
                                  uint64_t *rng,
                                  double P_out[6], double *se_opt20_out) {
    /* Precompute 64-bit all-ones / all-zeros masks for each shift D[s][r][c] */
    uint64_t Dmask[5][8][8];
    for (int s = 0; s < 5; s++) {
        for (int r = 0; r < m; r++) {
            for (int c = 0; c < m; c++) {
                Dmask[s][r][c] = ((T->D[s][r] >> c) & 1u) ? ~0ULL : 0ULL;
            }
        }
    }

    uint64_t cnt_k[6] = {0};
    /* For exact SE of Q5_opt20 at t=20: track sum and sum-of-squares of per-sample score */
    double w_k[6];
    /* Each sample with k invertible shifts contributes:
     * sum_{r=0}^5 ff[r] * (t)_r * C(k, r) / C(5, r) */
    static const double bin5[6] = {1.0, 5.0, 10.0, 10.0, 5.0, 1.0};
    for (int k = 0; k <= 5; k++) {
        double v = 0.0, tf = 1.0, ck = 1.0;
        for (int r = 0; r <= 5; r++) {
            if (r > 0) { tf *= (double)(20 - r + 1); ck = ck * (double)(k - r + 1) / (double)r; }
            if (r <= k) v += FF_OPT20[r] * tf * (ck / bin5[r]);
        }
        w_k[k] = v;
    }

    uint64_t X[8][8], W[8][8];
    for (int b = 0; b < n_batches; b++) {
        if (pregen_X) {
            memcpy(X, pregen_X[b], sizeof(X));
        } else {
            for (int r = 0; r < m; r++)
                for (int c = 0; c < m; c++)
                    X[r][c] = xorshift64(rng);
        }
        uint64_t dets[5];
        for (int s = 0; s < 5; s++) {
            for (int r = 0; r < m; r++)
                for (int c = 0; c < m; c++)
                    W[r][c] = X[r][c] ^ Dmask[s][r][c];
            dets[s] = det64_bitsliced(W, m);
        }
        /* Bit-sliced popcount of dets[0..4] across 64 lanes into 3-bit counter (c0, c1, c2) */
        /* 5-bit adder: first full adder on d0, d1, d2 -> (s0, k1) */
        uint64_t d0 = dets[0], d1 = dets[1], d2 = dets[2], d3 = dets[3], d4 = dets[4];
        uint64_t s0 = d0 ^ d1 ^ d2;
        uint64_t k1 = (d0 & d1) | (d2 & (d0 ^ d1));
        /* Add d3, d4 to s0 -> (b0, k2) */
        uint64_t b0 = s0 ^ d3 ^ d4;
        uint64_t k2 = (d3 & d4) | (s0 & (d3 ^ d4));
        /* Add k1, k2 -> (b1, b2) */
        uint64_t b1 = k1 ^ k2;
        uint64_t b2 = k1 & k2;

        cnt_k[0] += (uint64_t)__builtin_popcountll(~b2 & ~b1 & ~b0);
        cnt_k[1] += (uint64_t)__builtin_popcountll(~b2 & ~b1 &  b0);
        cnt_k[2] += (uint64_t)__builtin_popcountll(~b2 &  b1 & ~b0);
        cnt_k[3] += (uint64_t)__builtin_popcountll(~b2 &  b1 &  b0);
        cnt_k[4] += (uint64_t)__builtin_popcountll( b2 & ~b1 & ~b0);
        cnt_k[5] += (uint64_t)__builtin_popcountll( b2 & ~b1 &  b0);
    }

    double N = (double)n_batches * 64.0;
    double P[6] = {1.0, 0, 0, 0, 0, 0};
    for (int k = 1; k <= 5; k++) {
        double fk = (double)cnt_k[k] / N;
        double ck = 1.0;
        for (int r = 1; r <= k; r++) {
            ck = ck * (double)(k - r + 1) / (double)r;
            P[r] += fk * (ck / bin5[r]);
        }
    }
    for (int r = 0; r <= 5; r++) P_out[r] = P[r];

    if (se_opt20_out) {
        double mean = 0.0, sq = 0.0;
        for (int k = 0; k <= 5; k++) {
            double fk = (double)cnt_k[k] / N;
            mean += fk * w_k[k];
            sq += fk * w_k[k] * w_k[k];
        }
        double var = sq - mean * mean;
        if (var < 0.0) var = 0.0;
        *se_opt20_out = sqrt(var / N);
    }
}

static void mat_mul_u8(const uint8_t A[8], const uint8_t B[8], uint8_t C[8], int m) {
    for (int i = 0; i < m; i++) {
        uint8_t out = 0;
        for (int k = 0; k < m; k++) if ((A[i] >> k) & 1u) out ^= B[k];
        C[i] = out;
    }
}

static void make_companion(uint8_t C[8], int m) {
    memset(C, 0, 8);
    for (int r = 0; r < m - 1; r++) C[r] = (uint8_t)(1u << (r + 1));
    /* Irreducible polynomials over F_2 for m = 5, 6, 7, 8 */
    static const uint8_t polys[9] = {0, 0, 0x03, 0x03, 0x03, 0x05, 0x03, 0x03, 0x1B};
    C[m - 1] = polys[m];
}

static void build_structured_family(int m, int fid, Tuple5 *T, const char **name_out, uint64_t *rng) {
    if (m < 1 || m > 8) return;
    memset(T, 0, sizeof(*T));
    uint8_t mask = (uint8_t)((1u << m) - 1u);
    uint8_t I[8] = {0}, C[8] = {0}, C2[8] = {0}, C3[8] = {0};
    for (int r = 0; r < m; r++) I[r] = (uint8_t)(1u << r);
    make_companion(C, m);
    mat_mul_u8(C, C, C2, m);
    mat_mul_u8(C2, C, C3, m);

    switch (fid) {
    case 0:
        *name_out = "r1_commonU_aff3_2plane";
        T->D[1][0] = 1; T->D[2][0] = 2; T->D[3][0] = 3; T->D[4][0] = 4;
        break;
    case 1:
        *name_out = "r1_commonU_aff4";
        T->D[1][0] = 1; T->D[2][0] = 2; T->D[3][0] = 4; T->D[4][0] = 8;
        break;
    case 2:
        *name_out = "r1_mixed_uv";
        T->D[1][0] = 1; T->D[2][1] = 2; T->D[3][0] = 2; T->D[4][1] = 1;
        break;
    case 3:
        *name_out = "diag_E11_to_E44";
        T->D[1][0] = 1; T->D[2][1] = 2; T->D[3][2] = 4; T->D[4][3] = 8;
        break;
    case 4:
        *name_out = "singular_kronecker_L_plus_r1";
        for (int r = 0; r < m - 1; r++) {
            T->D[1][r] = (uint8_t)(1u << r);
            T->D[2][r] = (uint8_t)(1u << (r + 1));
        }
        T->D[3][0] = 1; T->D[3][m - 1] = (uint8_t)(1u << (m - 1));
        T->D[4][m - 1] = 1;
        break;
    case 5:
        *name_out = "jordan_plus_r1";
        for (int r = 0; r < m - 1; r++) T->D[1][r] = (uint8_t)(1u << (r + 1));
        for (int r = 0; r < m - 2; r++) T->D[2][r] = (uint8_t)(1u << (r + 2));
        T->D[3][0] = 1;
        for (int r = 0; r < m && r < 8; r++) T->D[4][r] = (uint8_t)(T->D[1][r] ^ I[r]);
        break;
    case 6:
        *name_out = "companion_field_powers";
        memcpy(T->D[1], I, 8);
        memcpy(T->D[2], C, 8);
        memcpy(T->D[3], C2, 8);
        memcpy(T->D[4], C3, 8);
        break;
    case 7:
        *name_out = "companion_2plane_plus1";
        memcpy(T->D[1], I, 8);
        memcpy(T->D[2], C, 8);
        for (int r = 0; r < m && r < 8; r++) T->D[3][r] = (uint8_t)(I[r] ^ C[r]);
        memcpy(T->D[4], C2, 8);
        break;
    case 8:
        *name_out = "block_f4_mix";
        memcpy(T->D[1], I, 8);
        /* C(x^2+x+1) blocks */
        for (int r = 0; r + 1 < m; r += 2) {
            T->D[2][r] = (uint8_t)(1u << (r + 1));
            T->D[2][r + 1] = (uint8_t)((1u << r) | (1u << (r + 1)));
        }
        for (int r = 0; r < m && r < 8; r++) T->D[3][r] = (uint8_t)(T->D[1][r] ^ T->D[2][r]);
        T->D[4][0] = 1;
        break;
    default:
        *name_out = "random_full_rank";
        for (int s = 1; s < 5; s++) {
            do {
                for (int r = 0; r < m; r++) T->D[s][r] = (uint8_t)(xorshift64(rng) & mask);
            } while (!scalar_det(T->D[s], m));
        }
        break;
    }
}

/* CRN Simulated Annealing maximizing objective (obj_type 0 = Q5_opt20 at t=20, 1 = Q5_shift at t=18) */
static void run_sa_adversary(int m, int obj_type, int n_restarts, int steps_per_restart,
                             uint64_t *rng, Tuple5 *best_out) {
    /* Pre-generate 256 CRN batches (= 16,384 matrices) for fast noise-free SA evaluation */
    static uint64_t crn_X[256][8][8];
    for (int b = 0; b < 256; b++)
        for (int r = 0; r < m; r++)
            for (int c = 0; c < m; c++)
                crn_X[b][r][c] = xorshift64(rng);

    const double *ff = (obj_type == 0) ? FF_OPT20 : FF_SHIFT;
    int t_val = (obj_type == 0) ? 20 : 18;
    double c_inf = c_inf_val();
    uint8_t mask = (uint8_t)((1u << m) - 1u);

    double global_best = -1e18;
    Tuple5 global_T;
    memset(&global_T, 0, sizeof(global_T));

    for (int rep = 0; rep < n_restarts; rep++) {
        Tuple5 cur;
        memset(&cur, 0, sizeof(cur));
        if (rep < 4) {
            const char *dummy = NULL;
            int seeds[4] = {6, 7, 9, 0};
            build_structured_family(m, seeds[rep], &cur, &dummy, rng);
        } else {
            do {
                for (int s = 1; s < 5; s++)
                    for (int r = 0; r < m; r++)
                        cur.D[s][r] = (uint8_t)(xorshift64(rng) & mask);
            } while (!tuple5_distinct(&cur, m));
        }

        double P[6];
        eval_tuple5_bitsliced(&cur, m, 256, crn_X, NULL, P, NULL);
        /* Optimize asymptotic-calibrated score so finite-m c_m shift doesn't distort high-m search */
        double P_cal[6] = {1.0, c_inf, c_inf * P[2] / P[1], c_inf * P[3] / P[1],
                           c_inf * P[4] / P[1], c_inf * P[5] / P[1]};
        double cur_val = eval_poly_from_P(ff, t_val, P_cal);
        if (cur_val > global_best) { global_best = cur_val; global_T = cur; }

        for (int step = 0; step < steps_per_restart; step++) {
            double temp = 150.0 * pow(0.02, (double)step / (double)steps_per_restart);
            Tuple5 cand = cur;
            int move = (int)(xorshift64(rng) % 3);
            int s = 1 + (int)(xorshift64(rng) % 4);
            if (move == 0) {
                /* Single bit flip */
                int r = (int)(xorshift64(rng) % (uint64_t)m);
                int c = (int)(xorshift64(rng) % (uint64_t)m);
                cand.D[s][r] ^= (uint8_t)(1u << c);
            } else if (move == 1) {
                /* Rank-1 perturbation u v^T */
                uint8_t u = (uint8_t)(1u + (xorshift64(rng) % (uint64_t)((1u << m) - 1u)));
                uint8_t v = (uint8_t)(1u + (xorshift64(rng) % (uint64_t)((1u << m) - 1u)));
                for (int r = 0; r < m; r++) if ((u >> r) & 1u) cand.D[s][r] ^= v;
            } else {
                /* Replace one matrix with XOR of two others + bit flip */
                int s2 = (int)(xorshift64(rng) % 5);
                int r = (int)(xorshift64(rng) % (uint64_t)m);
                int c = (int)(xorshift64(rng) % (uint64_t)m);
                for (int i = 0; i < m; i++) cand.D[s][i] ^= cand.D[s2][i];
                cand.D[s][r] ^= (uint8_t)(1u << c);
            }
            if (!tuple5_distinct(&cand, m)) continue;

            eval_tuple5_bitsliced(&cand, m, 256, crn_X, NULL, P, NULL);
            double Pc[6] = {1.0, c_inf, c_inf * P[2] / P[1], c_inf * P[3] / P[1],
                            c_inf * P[4] / P[1], c_inf * P[5] / P[1]};
            double cand_val = eval_poly_from_P(ff, t_val, Pc);
            double diff = cand_val - cur_val;
            if (diff >= 0.0 || ((double)(xorshift64(rng) >> 11) * (1.0 / 9007199254740992.0)) < exp(diff / temp)) {
                cur = cand;
                cur_val = cand_val;
                if (cur_val > global_best) {
                    global_best = cur_val;
                    global_T = cur;
                }
            }
        }
    }
    *best_out = global_T;
}

int main(void) {
    self_test_bitsliced();
    uint64_t rng = 0x20261217DEADBEEFULL;
    double c_inf = c_inf_val();

    for (int m = 5; m <= 8; m++) {
        double worst_opt20_fin = -1e18, worst_opt20_cal = -1e18;
        double worst_sh18_fin = -1e18, worst_sh18_cal = -1e18;
        char worst_opt20_name[64] = "";
        char worst_sh18_name[64] = "";

        /* 10 structured families, 1,024,000 samples (16,000 bit-sliced batches) each */
        for (int fid = 0; fid < 10; fid++) {
            Tuple5 T;
            const char *name = NULL;
            build_structured_family(m, fid, &T, &name, &rng);
            double P[6], se_opt20 = 0.0;
            eval_tuple5_bitsliced(&T, m, 16000, NULL, &rng, P, &se_opt20);
            double P_cal[6] = {1.0, c_inf, c_inf * P[2] / P[1], c_inf * P[3] / P[1],
                               c_inf * P[4] / P[1], c_inf * P[5] / P[1]};
            double opt20_fin = eval_poly_from_P(FF_OPT20, 20, P);
            double opt20_cal = eval_poly_from_P(FF_OPT20, 20, P_cal);
            double sh18_fin = eval_poly_from_P(FF_SHIFT, 18, P);
            double sh18_cal = eval_poly_from_P(FF_SHIFT, 18, P_cal);

            printf("STRUCT m=%d name=%s q2=%.6f q3=%.6f q4=%.6f q5=%.6f opt20_fin=%+.2f opt20_cal=%+.2f se=%.2f sh18_fin=%+.2f sh18_cal=%+.2f\n",
                   m, name, P[2] / P[1], P[3] / P[1], P[4] / P[1], P[5] / P[1],
                   opt20_fin, opt20_cal, se_opt20, sh18_fin, sh18_cal);

            if (opt20_fin > worst_opt20_fin) worst_opt20_fin = opt20_fin;
            if (opt20_cal > worst_opt20_cal) { worst_opt20_cal = opt20_cal; snprintf(worst_opt20_name, 64, "%s", name); }
            if (sh18_fin > worst_sh18_fin) worst_sh18_fin = sh18_fin;
            if (sh18_cal > worst_sh18_cal) { worst_sh18_cal = sh18_cal; snprintf(worst_sh18_name, 64, "%s", name); }
        }

        /* Adversarial SA for Q5_opt20 (t=20) and Q5_shift (t=18), followed by 2,048,000-sample unbiased audit */
        for (int obj = 0; obj < 2; obj++) {
            Tuple5 best_T;
            run_sa_adversary(m, obj, 8, 250, &rng, &best_T);
            double P[6], se_opt20 = 0.0;
            eval_tuple5_bitsliced(&best_T, m, 32000, NULL, &rng, P, &se_opt20);
            double P_cal[6] = {1.0, c_inf, c_inf * P[2] / P[1], c_inf * P[3] / P[1],
                               c_inf * P[4] / P[1], c_inf * P[5] / P[1]};
            double opt20_fin = eval_poly_from_P(FF_OPT20, 20, P);
            double opt20_cal = eval_poly_from_P(FF_OPT20, 20, P_cal);
            double sh18_fin = eval_poly_from_P(FF_SHIFT, 18, P);
            double sh18_cal = eval_poly_from_P(FF_SHIFT, 18, P_cal);
            const char *tag = (obj == 0) ? "SA_OPT20" : "SA_SH18";
            printf("%s m=%d samples=2048000 q2=%.6f q3=%.6f q4=%.6f q5=%.6f opt20_fin=%+.2f opt20_cal=%+.2f se=%.2f sh18_fin=%+.2f sh18_cal=%+.2f\n",
                   tag, m, P[2] / P[1], P[3] / P[1], P[4] / P[1], P[5] / P[1],
                   opt20_fin, opt20_cal, se_opt20, sh18_fin, sh18_cal);
            if (opt20_cal > worst_opt20_cal) { worst_opt20_cal = opt20_cal; snprintf(worst_opt20_name, 64, "%s", tag); }
            if (sh18_cal > worst_sh18_cal) { worst_sh18_cal = sh18_cal; snprintf(worst_sh18_name, 64, "%s", tag); }
        }

        printf("SUMMARY_M m=%d worst_opt20_cal=%+.2f (%s) worst_sh18_cal=%+.2f (%s)\n",
               m, worst_opt20_cal, worst_opt20_name, worst_sh18_cal, worst_sh18_name);
    }
    return 0;
}
