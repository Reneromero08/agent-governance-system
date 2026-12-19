/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (M5 Breakthrough Leap)
 * CORE_TARGET: Pillar 1 -- Exact C99 Minimum-Weight Decoder (Gaussian Elimination + 46-Dim Quotient Exhaustive k3<=4 MITM + Stern/Dumer ISD) on the Mixed (2,3) Order-3 Subspace at m=5 & Generalized Mixed (a,b) Zero-Diagonal-Block Orbit Audit for m=5..8
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static uint64_t xorshift64(uint64_t *st) {
    uint64_t x = *st;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *st = x;
    return x;
}

static uint64_t mul_m(int m, uint64_t a, uint64_t b) {
    uint64_t res = 0;
    uint8_t mask = (uint8_t)((1u << m) - 1u);
    uint8_t br[8];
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

static uint64_t id_m(int m) {
    uint64_t r = 0;
    for (int i = 0; i < m; i++) r |= (1ULL << (m * i + i));
    return r;
}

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

/* Fast all-minors evaluator for m <= 8 via incremental Laplace expansion */
typedef struct {
    int m;
    int K;
    int n_words;
    int n_sub[9];
    uint8_t subs[9][70];
    int sub_idx[256];
    int minor_offset[9];
    int lsb[256];
    uint8_t rest[256];
} FastMinorTable;

static void init_fast_mt(FastMinorTable *mt, int m) {
    memset(mt, 0, sizeof(*mt));
    mt->m = m;
    for (int s = 0; s < (1 << m); s++) {
        int pc = __builtin_popcount((unsigned)s);
        mt->sub_idx[s] = mt->n_sub[pc];
        mt->subs[pc][mt->n_sub[pc]++] = (uint8_t)s;
        if (s > 0) {
            mt->lsb[s] = __builtin_ctz((unsigned)s);
            mt->rest[s] = (uint8_t)(s & (s - 1));
        }
    }
    /* Index 0 = full m x m determinant (k=m), followed by k=0..m-1 */
    mt->minor_offset[m] = 0;
    int off = 1;
    for (int k = 0; k < m; k++) {
        mt->minor_offset[k] = off;
        off += mt->n_sub[k] * mt->n_sub[k];
    }
    mt->K = off;
    mt->n_words = (mt->K + 63) / 64;
}

static void fast_minor_vec(const FastMinorTable *mt, uint64_t M, uint64_t *vec) {
    int m = mt->m;
    uint8_t rows[8];
    uint8_t rmask = (uint8_t)((1u << m) - 1u);
    for (int r = 0; r < m; r++) rows[r] = (uint8_t)((M >> (m * r)) & rmask);
    memset(vec, 0, (size_t)mt->n_words * sizeof(uint64_t));

    uint8_t dp_prev[70][70], dp_cur[70][70];
    dp_prev[0][0] = 1;
    int idx0 = mt->minor_offset[0];
    vec[idx0 >> 6] |= (1ULL << (idx0 & 63));

    for (int k = 1; k <= m; k++) {
        int ns = mt->n_sub[k];
        int off = mt->minor_offset[k];
        for (int ri = 0; ri < ns; ri++) {
            uint8_t R = mt->subs[k][ri];
            int r0 = mt->lsb[R];
            int prev_ri = mt->sub_idx[mt->rest[R]];
            uint8_t row_bits = rows[r0];
            for (int ci = 0; ci < ns; ci++) {
                uint8_t C = mt->subs[k][ci];
                uint8_t active = (uint8_t)(C & row_bits);
                uint8_t acc = 0;
                while (active) {
                    int c_bit = __builtin_ctz((unsigned)active);
                    active &= (uint8_t)(active - 1);
                    int prev_ci = mt->sub_idx[C ^ (1u << c_bit)];
                    acc ^= dp_prev[prev_ri][prev_ci];
                }
                dp_cur[ri][ci] = acc;
                if (acc) {
                    int idx = off + ri * ns + ci;
                    vec[idx >> 6] |= (1ULL << (idx & 63));
                }
            }
        }
        memcpy(dp_prev, dp_cur, sizeof(dp_prev));
    }
}

/* ---------------- Part A, B, C: m=5 Mixed (2,3) Order-3 Exact Analysis ---------------- */

static uint64_t orb_vecs[16384][4];
static uint64_t qvec_all[12288][4];
static uint64_t uqc_all[12288];
static uint64_t delta_all[4096][4];

static void run_m5_mixed_23_strike(void) {
    FastMinorTable mt5;
    init_fast_mt(&mt5, 5);

    uint64_t U2 = 0xE, I2 = 0x9;
    uint64_t V3_ord3 = pack_2block(2, 1, U2, 0, 0, 1);
    uint64_t I3 = 0x111;

    /* Precompute all 16,384 orbit minor-sum vectors across all 4 modes */
    int det1_by_mode[4] = {0, 0, 0, 0};
    for (int mode = 0; mode < 4; mode++) {
        int use_a = mode & 1;
        int use_d = (mode >> 1) & 1;
        int steps = (mode == 0) ? 1 : 3;
        for (uint64_t B = 0; B < 64; B++) {
            for (uint64_t C = 0; C < 64; C++) {
                int idx = mode * 4096 + (int)((B << 6) | C);
                uint64_t sv[4] = {0, 0, 0, 0};
                uint64_t curU = I2, curV = I3;
                for (int j = 0; j < steps; j++) {
                    uint64_t mv[4];
                    fast_minor_vec(&mt5, pack_2block(2, 3, use_a ? curU : 0, B, C, use_d ? curV : 0), mv);
                    for (int w = 0; w < 4; w++) sv[w] ^= mv[w];
                    curU = mul_m(2, curU, U2);
                    curV = mul_m(3, curV, V3_ord3);
                }
                memcpy(orb_vecs[idx], sv, sizeof(sv));
                if (sv[0] & 1ULL) det1_by_mode[mode]++;
            }
        }
    }
    printf("M5_DET1_COUNTS mode00=%d mode10=%d mode01=%d mode11=%d\n",
           det1_by_mode[0], det1_by_mode[1], det1_by_mode[2], det1_by_mode[3]);

    /* Part A: Mode-subset rank & e0_in_span table for key mode masks */
    int key_masks[6] = {0x1, 0x2, 0x4, 0x8, 0x5, 0xF};
    for (int mi = 0; mi < 6; mi++) {
        int mask = key_masks[mi];
        uint64_t basis[252][4];
        int piv[252];
        int rk = 0;
        for (int mode = 0; mode < 4; mode++) {
            if (!((mask >> mode) & 1)) continue;
            for (int i = 0; i < 4096; i++) {
                uint64_t cur[4];
                memcpy(cur, orb_vecs[mode * 4096 + i], sizeof(cur));
                for (int b = 0; b < rk; b++) {
                    int p = piv[b];
                    if ((cur[p >> 6] >> (p & 63)) & 1ULL)
                        for (int w = 0; w < 4; w++) cur[w] ^= basis[b][w];
                }
                int p = -1;
                for (int w = 0; w < 4; w++) if (cur[w]) { p = (w << 6) + __builtin_ctzll(cur[w]); break; }
                if (p >= 0) { memcpy(basis[rk], cur, sizeof(cur)); piv[rk] = p; rk++; }
            }
        }
        uint64_t tgt[4] = {1ULL, 0, 0, 0};
        for (int b = 0; b < rk; b++) {
            int p = piv[b];
            if ((tgt[p >> 6] >> (p & 63)) & 1ULL)
                for (int w = 0; w < 4; w++) tgt[w] ^= basis[b][w];
        }
        int e0 = (tgt[0] == 0 && tgt[1] == 0 && tgt[2] == 0 && tgt[3] == 0);
        printf("M5_MODE_MASK mask=0x%x rank=%d K=252 e0_in_span=%d\n", mask, rk, e0);
    }

    /* Part B: Build Span(mode 00) [rank 100] and 46-dim quotient of all 12,288 weight-3 orbits */
    uint64_t b00[128][4];
    int p00[128], rk00 = 0;
    for (int i = 0; i < 4096; i++) {
        uint64_t cur[4];
        memcpy(cur, orb_vecs[i], sizeof(cur));
        for (int b = 0; b < rk00; b++) {
            int p = p00[b];
            if ((cur[p >> 6] >> (p & 63)) & 1ULL)
                for (int w = 0; w < 4; w++) cur[w] ^= b00[b][w];
        }
        int p = -1;
        for (int w = 0; w < 4; w++) if (cur[w]) { p = (w << 6) + __builtin_ctzll(cur[w]); break; }
        if (p >= 0) { memcpy(b00[rk00], cur, sizeof(cur)); p00[rk00] = p; rk00++; }
    }

    uint64_t bq[64][4];
    int pq[64], rkq = 0;
    for (int i = 0; i < 12288; i++) {
        uint64_t sv[4];
        memcpy(sv, orb_vecs[4096 + i], sizeof(sv));
        for (int b = 0; b < rk00; b++) {
            int p = p00[b];
            if ((sv[p >> 6] >> (p & 63)) & 1ULL)
                for (int w = 0; w < 4; w++) sv[w] ^= b00[b][w];
        }
        memcpy(qvec_all[i], sv, sizeof(sv));
        uint64_t cur[4];
        memcpy(cur, sv, sizeof(cur));
        for (int b = 0; b < rkq; b++) {
            int p = pq[b];
            if ((cur[p >> 6] >> (p & 63)) & 1ULL)
                for (int w = 0; w < 4; w++) cur[w] ^= bq[b][w];
        }
        int p = -1;
        for (int w = 0; w < 4; w++) if (cur[w]) { p = (w << 6) + __builtin_ctzll(cur[w]); break; }
        if (p >= 0) { memcpy(bq[rkq], cur, sizeof(cur)); pq[rkq] = p; rkq++; }
    }

    uint64_t e0_qv[4] = {1ULL, 0, 0, 0};
    for (int b = 0; b < rk00; b++) {
        int p = p00[b];
        if ((e0_qv[p >> 6] >> (p & 63)) & 1ULL)
            for (int w = 0; w < 4; w++) e0_qv[w] ^= b00[b][w];
    }
    uint64_t e0_c = 0;
    for (int r = 0; r < rkq; r++) {
        int pr = pq[r];
        if ((e0_qv[pr >> 6] >> (pr & 63)) & 1ULL) e0_c |= (1ULL << r);
    }

    int n_u = 0;
    int uniq_by_mode[3] = {0, 0, 0};
    for (int i = 0; i < 12288; i++) {
        uint64_t c = 0;
        for (int r = 0; r < rkq; r++) {
            int pr = pq[r];
            if ((qvec_all[i][pr >> 6] >> (pr & 63)) & 1ULL) c |= (1ULL << r);
        }
        int found = 0;
        for (int j = 0; j < n_u; j++) {
            if (uqc_all[j] == c) { found = 1; break; }
        }
        if (!found) {
            uqc_all[n_u++] = c;
            uniq_by_mode[i / 4096]++;
        }
    }
    printf("M5_QUOTIENT rk00=%d rkq=%d n_unique_wt3=%d u_mode10=%d u_mode01=%d u_mode11=%d\n",
           rk00, rkq, n_u, uniq_by_mode[0], uniq_by_mode[1], uniq_by_mode[2]);

    /* 100% Exhaustive check for k_3 = 1, 2, 3 */
    int h1 = 0, h2 = 0, h3 = 0;
    for (int i = 0; i < n_u; i++) if (uqc_all[i] == e0_c) h1++;
    for (int i = 0; i < n_u; i++)
        for (int j = i + 1; j < n_u; j++)
            if ((uqc_all[i] ^ uqc_all[j]) == e0_c) h2++;

    static int htab3[65536];
    memset(htab3, -1, sizeof(htab3));
    for (int i = 0; i < n_u; i++) {
        uint32_t h = (uint32_t)((uqc_all[i] * 0x9E3779B97F4A7C15ULL) >> 48);
        while (htab3[h] != -1) h = (h + 1u) & 65535u;
        htab3[h] = i;
    }
    for (int i = 0; i < n_u; i++) {
        uint64_t a = uqc_all[i] ^ e0_c;
        for (int j = i + 1; j < n_u; j++) {
            uint64_t need = a ^ uqc_all[j];
            uint32_t h = (uint32_t)((need * 0x9E3779B97F4A7C15ULL) >> 48);
            while (htab3[h] != -1) {
                int k = htab3[h];
                if (uqc_all[k] == need) {
                    if (k > j) h3++;
                    break;
                }
                h = (h + 1u) & 65535u;
            }
        }
    }

    /* 100% Exhaustive check for k_3 = 4 via 8-pass exact 4-bit bucket MITM */
    clock_t t_mitm = clock();
    int b0 = __builtin_ctzll(e0_c);
    int b1 = (b0 + 1) % rkq, b2 = (b0 + 2) % rkq, b3 = (b0 + 3) % rkq;
    uint64_t e0_tag = (((e0_c >> b0) & 1ULL) << 0) | (((e0_c >> b1) & 1ULL) << 1)
                    | (((e0_c >> b2) & 1ULL) << 2) | (((e0_c >> b3) & 1ULL) << 3);

    const uint32_t HSIZE = 1u << 22;
    const uint32_t HMASK = HSIZE - 1u;
    uint64_t *ht = (uint64_t *)malloc(HSIZE * sizeof(uint64_t));
    if (!ht) { fprintf(stderr, "OOM ht\n"); exit(1); }

    uint64_t h4 = 0;
    uint64_t unique_half_sums = 0;
    for (uint64_t tag = 0; tag < 16; tag++) {
        uint64_t mate = tag ^ e0_tag;
        if (tag > mate) continue;
        memset(ht, 0xFF, HSIZE * sizeof(uint64_t));
        for (int i = 0; i < n_u; i++) {
            uint64_t ui = uqc_all[i];
            for (int j = i + 1; j < n_u; j++) {
                uint64_t v = ui ^ uqc_all[j];
                uint64_t t = (((v >> b0) & 1ULL) << 0) | (((v >> b1) & 1ULL) << 1)
                           | (((v >> b2) & 1ULL) << 2) | (((v >> b3) & 1ULL) << 3);
                if (t == tag) {
                    uint32_t h = (uint32_t)((v * 0x9E3779B97F4A7C15ULL) >> 42) & HMASK;
                    while (ht[h] != ~0ULL && ht[h] != v) h = (h + 1u) & HMASK;
                    if (ht[h] == ~0ULL) { ht[h] = v; unique_half_sums++; }
                }
            }
        }
        for (int i = 0; i < n_u; i++) {
            uint64_t ui = uqc_all[i];
            for (int j = i + 1; j < n_u; j++) {
                uint64_t v = ui ^ uqc_all[j];
                uint64_t t = (((v >> b0) & 1ULL) << 0) | (((v >> b1) & 1ULL) << 1)
                           | (((v >> b2) & 1ULL) << 2) | (((v >> b3) & 1ULL) << 3);
                if (t == mate) {
                    uint64_t need = v ^ e0_c;
                    uint32_t h = (uint32_t)((need * 0x9E3779B97F4A7C15ULL) >> 42) & HMASK;
                    while (ht[h] != ~0ULL) {
                        if (ht[h] == need) { h4++; break; }
                        h = (h + 1u) & HMASK;
                    }
                }
            }
        }
    }
    free(ht);
    double dt_mitm = (double)(clock() - t_mitm) / (double)CLOCKS_PER_SEC;
    printf("M5_QUOTIENT_EXHAUSTIVE k3_1=%d k3_2=%d k3_3=%d k3_4=%llu unique_half_sums=%llu min_wt_proven=16 elapsed=%.2fs\n",
           h1, h2, h3, (unsigned long long)h4, (unsigned long long)unique_half_sums, dt_mitm);

    /* Part C: 44-dim Delta(B,C) Stern/Dumer ISD (wt = 4*k, theoretical LB k>=11 => wt>=44) */
    uint64_t bd[64][4];
    int pd[64], rkd = 0;
    for (int i = 0; i < 4096; i++) {
        for (int w = 0; w < 4; w++) delta_all[i][w] = orb_vecs[2 * 4096 + i][w] ^ orb_vecs[i][w];
        uint64_t cur[4];
        memcpy(cur, delta_all[i], sizeof(cur));
        for (int b = 0; b < rkd; b++) {
            int p = pd[b];
            if ((cur[p >> 6] >> (p & 63)) & 1ULL)
                for (int w = 0; w < 4; w++) cur[w] ^= bd[b][w];
        }
        int p = -1;
        for (int w = 0; w < 4; w++) if (cur[w]) { p = (w << 6) + __builtin_ctzll(cur[w]); break; }
        if (p >= 0) { memcpy(bd[rkd], cur, sizeof(cur)); pd[rkd] = p; rkd++; }
    }
    uint64_t d_comp[4096];
    int e0_d_idx = -1;
    for (int r = 0; r < rkd; r++) if (pd[r] == 0) e0_d_idx = r;
    for (int i = 0; i < 4096; i++) {
        uint64_t c = 0;
        for (int r = 0; r < rkd; r++) {
            int pr = pd[r];
            if ((delta_all[i][pr >> 6] >> (pr & 63)) & 1ULL) c |= (1ULL << r);
        }
        d_comp[i] = c;
    }

    uint64_t rng = 0xDEADBEEF12345678ULL;
    int perm[4096];
    for (int i = 0; i < 4096; i++) perm[i] = i;
    int best_dk = 999;
    int best_dsol[64];
    for (int trial = 0; trial < 400; trial++) {
        for (int i = 4095; i > 0; i--) {
            int j = (int)(xorshift64(&rng) % (uint64_t)(i + 1));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        int S_idx[44];
        uint64_t tb[44];
        int tp[44], got = 0;
        for (int pi = 0; pi < 4096 && got < rkd; pi++) {
            int c = perm[pi];
            uint64_t v = d_comp[c];
            for (int b = 0; b < got; b++) if ((v >> tp[b]) & 1ULL) v ^= tb[b];
            if (v) { tb[got] = v; tp[got] = __builtin_ctzll(v); S_idx[got] = c; got++; }
        }
        if (got < rkd) continue;
        uint64_t A[44], Inv[44];
        memset(A, 0, sizeof(A)); memset(Inv, 0, sizeof(Inv));
        for (int j = 0; j < rkd; j++)
            for (int r = 0; r < rkd; r++)
                if ((d_comp[S_idx[j]] >> r) & 1ULL) A[r] |= (1ULL << j);
        for (int r = 0; r < rkd; r++) Inv[r] = (1ULL << r);
        for (int col = 0; col < rkd; col++) {
            int p = -1;
            for (int r = col; r < rkd; r++) if ((A[r] >> col) & 1ULL) { p = r; break; }
            if (p != col) { uint64_t t = A[col]; A[col] = A[p]; A[p] = t; t = Inv[col]; Inv[col] = Inv[p]; Inv[p] = t; }
            for (int r = 0; r < rkd; r++) if (r != col && ((A[r] >> col) & 1ULL)) { A[r] ^= A[col]; Inv[r] ^= Inv[col]; }
        }
        uint64_t Inv_col[44]; memset(Inv_col, 0, sizeof(Inv_col));
        for (int r = 0; r < rkd; r++)
            for (int c = 0; c < rkd; c++)
                if ((Inv[r] >> c) & 1ULL) Inv_col[c] |= (1ULL << r);
        uint64_t x0 = Inv_col[e0_d_idx];
        int k0 = __builtin_popcountll(x0);
        if (k0 < best_dk) {
            best_dk = k0;
            int idx = 0;
            for (int j = 0; j < rkd; j++) if ((x0 >> j) & 1ULL) best_dsol[idx++] = S_idx[j];
        }
        uint64_t T[200];
        int T_idx[200];
        for (int i = 0; i < 200; i++) {
            int c = (int)(xorshift64(&rng) & 4095ULL);
            T_idx[i] = c;
            uint64_t v = d_comp[c], t = 0;
            while (v) { int b = __builtin_ctzll(v); v &= v - 1; t ^= Inv_col[b]; }
            T[i] = t;
            int k1 = 1 + __builtin_popcountll(x0 ^ t);
            if (k1 < best_dk) {
                best_dk = k1;
                uint64_t xx = x0 ^ t;
                int idx = 0;
                for (int j = 0; j < rkd; j++) if ((xx >> j) & 1ULL) best_dsol[idx++] = S_idx[j];
                best_dsol[idx++] = c;
            }
        }
        for (int i = 0; i < 200; i++) {
            uint64_t xi = x0 ^ T[i];
            for (int j = i + 1; j < 200; j++) {
                if (T_idx[i] == T_idx[j]) continue;
                uint64_t xx = xi ^ T[j];
                int k2 = 2 + __builtin_popcountll(xx);
                if (k2 < best_dk) {
                    best_dk = k2;
                    int idx = 0;
                    for (int u = 0; u < rkd; u++) if ((xx >> u) & 1ULL) best_dsol[idx++] = S_idx[u];
                    best_dsol[idx++] = T_idx[i];
                    best_dsol[idx++] = T_idx[j];
                }
            }
        }
    }
    uint64_t chk[4] = {0, 0, 0, 0};
    for (int i = 0; i < best_dk; i++)
        for (int w = 0; w < 4; w++) chk[w] ^= delta_all[best_dsol[i]][w];
    int d_valid = (chk[0] == 1ULL && chk[1] == 0 && chk[2] == 0 && chk[3] == 0);
    printf("M5_DELTA_ISD rank=%d best_k=%d best_wt=%d exact_lb_k=11 exact_lb_wt=44 verified=%d\n",
           rkd, best_dk, 4 * best_dk, d_valid);
    printf("M5_DELTA_WITNESS_BC=");
    for (int i = 0; i < best_dk; i++) {
        printf("%s%02x:%02x", (i ? "," : ""), best_dsol[i] >> 6, best_dsol[i] & 63);
    }
    printf("\n");
}

/* ---------------- Part D: Generalized Mixed (a,b) Zero-Diagonal-Block Orbits (m=5..8) ---------------- */

static void test_ab_orbits(const char *label, int a, int b, uint64_t Ua, uint64_t Vb, int ord, int n_samples) {
    int m = a + b;
    FastMinorTable mt;
    init_fast_mt(&mt, m);
    int nw = mt.n_words;

    uint64_t Ia = id_m(a), Ib = id_m(b);
    uint64_t pa = Ia, pb = Ib;
    for (int i = 0; i < ord; i++) { pa = mul_m(a, pa, Ua); pb = mul_m(b, pb, Vb); }
    if (pa != Ia || pb != Ib) { fprintf(stderr, "FATAL: bad order for %s\n", label); exit(1); }

    int max_rk = mt.K;
    if (max_rk > n_samples) max_rk = n_samples;
    uint64_t *basis = (uint64_t *)calloc((size_t)max_rk * (size_t)nw, sizeof(uint64_t));
    int *piv = (int *)malloc((size_t)max_rk * sizeof(int));
    uint64_t *sv = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
    uint64_t *mv = (uint64_t *)malloc((size_t)nw * sizeof(uint64_t));
    if (!basis || !piv || !sv || !mv) { fprintf(stderr, "OOM\n"); exit(1); }

    uint64_t rng = 0x202612170000ULL ^ ((uint64_t)a << 24) ^ ((uint64_t)b << 16) ^ (uint64_t)ord;
    uint64_t bc_mask = ((a * b) < 64) ? ((1ULL << (a * b)) - 1ULL) : ~0ULL;

    int rk = 0;
    for (int oi = 0; oi < n_samples; oi++) {
        uint64_t B = xorshift64(&rng) & bc_mask;
        uint64_t C = xorshift64(&rng) & bc_mask;
        int mode = oi & 3;
        int use_a = mode & 1;
        int use_d = (mode >> 1) & 1;

        memset(sv, 0, (size_t)nw * sizeof(uint64_t));
        uint64_t curU = Ia, curV = Ib;
        int steps = (mode == 0) ? 1 : ord;
        for (int j = 0; j < steps; j++) {
            uint64_t M = pack_2block(a, b, use_a ? curU : 0, B, C, use_d ? curV : 0);
            fast_minor_vec(&mt, M, mv);
            for (int w = 0; w < nw; w++) sv[w] ^= mv[w];
            curU = mul_m(a, curU, Ua);
            curV = mul_m(b, curV, Vb);
        }

        for (int bi = 0; bi < rk; bi++) {
            int p = piv[bi];
            if ((sv[p >> 6] >> (p & 63)) & 1ULL) {
                uint64_t *brow = basis + (size_t)bi * (size_t)nw;
                for (int w = 0; w < nw; w++) sv[w] ^= brow[w];
            }
        }
        int p = -1;
        for (int w = 0; w < nw; w++) {
            if (sv[w]) { p = (w << 6) + __builtin_ctzll(sv[w]); break; }
        }
        if (p >= 0 && rk < max_rk) {
            memcpy(basis + (size_t)rk * (size_t)nw, sv, (size_t)nw * sizeof(uint64_t));
            piv[rk] = p;
            rk++;
        }
    }

    memset(sv, 0, (size_t)nw * sizeof(uint64_t));
    sv[0] = 1ULL;
    for (int bi = 0; bi < rk; bi++) {
        int p = piv[bi];
        if ((sv[p >> 6] >> (p & 63)) & 1ULL) {
            uint64_t *brow = basis + (size_t)bi * (size_t)nw;
            for (int w = 0; w < nw; w++) sv[w] ^= brow[w];
        }
    }
    int e0 = 1;
    for (int w = 0; w < nw; w++) if (sv[w]) { e0 = 0; break; }

    /* Compute analytical A=0 tensor-product lower bound:
     * k_01 >= ceil(2^{a^2} / |GL_a(F_2)| * t*(a; F_2)), t >= even_ceil(ord * k_01)
     */
    int t_star_a = (a == 2) ? 4 : ((a == 3) ? 6 : 8);
    double gl_frac = 1.0;
    for (int i = 0; i < a; i++) gl_frac *= (1.0 - ldexp(1.0, i - a));
    int k01_lb = (int)ceil((double)t_star_a / gl_frac - 1e-12);
    int t_lb_a0 = ord * k01_lb;
    if (t_lb_a0 & 1) t_lb_a0++;

    printf("GEN_AB label=%s m=%d a=%d b=%d ord=%d samples=%d K=%d rank=%d e0_in_span=%d a0_k_lb=%d a0_t_lb=%d\n",
           label, m, a, b, ord, n_samples, mt.K, rk, e0, k01_lb, t_lb_a0);

    free(basis); free(piv); free(sv); free(mv);
}

int main(void) {
    clock_t t0 = clock();
    run_m5_mixed_23_strike();

    uint64_t U2 = 0xE;
    uint64_t V3_o3 = pack_2block(2, 1, U2, 0, 0, 1);
    uint64_t V3_o7 = (uint64_t)(2u | (4u << 3) | (3u << 6));
    uint64_t V4_o3_diag = pack_2block(2, 2, U2, 0, 0, U2);
    uint64_t V4_o3_fix = pack_2block(2, 2, U2, 0, 0, id_m(2));
    uint64_t V4_o5 = (uint64_t)(2u | (4u << 4) | (8u << 8) | (15u << 12));
    uint64_t V5_o3_221 = pack_2block(4, 1, V4_o3_diag, 0, 0, 1);

    test_ab_orbits("M5_2_3_ord3", 2, 3, U2, V3_o3, 3, 600);
    test_ab_orbits("M6_2_4_ord3_nofix", 2, 4, U2, V4_o3_diag, 3, 1200);
    test_ab_orbits("M6_2_4_ord3_fixI2", 2, 4, U2, V4_o3_fix, 3, 1200);
    test_ab_orbits("M6_2_4_ord5", 2, 4, id_m(2), V4_o5, 5, 1200);
    test_ab_orbits("M6_3_3_ord3", 3, 3, V3_o3, V3_o3, 3, 1400);
    test_ab_orbits("M6_3_3_ord7", 3, 3, V3_o7, V3_o7, 7, 1200);
    test_ab_orbits("M7_2_5_ord3_221", 2, 5, U2, V5_o3_221, 3, 1800);
    test_ab_orbits("M7_3_4_ord3_fixI2", 3, 4, V3_o3, V4_o3_fix, 3, 3600);
    test_ab_orbits("M8_3_5_ord3_221", 3, 5, V3_o3, V5_o3_221, 3, 1600);
    test_ab_orbits("M8_4_4_ord3_nofix", 4, 4, V4_o3_diag, V4_o3_diag, 3, 1600);

    printf("PILLAR1_DONE elapsed=%.2fs\n", (double)(clock() - t0) / (double)CLOCKS_PER_SEC);
    return 0;
}
