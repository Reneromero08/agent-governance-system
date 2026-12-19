/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (S22 General Law & All-m Asymptotic Breakthrough)
 * CORE_TARGET: Compression probe at m=6, t=18 (S20-minus-2 incremental 924-minor SA + Z3 6-orbit probe)
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NMINORS 924
#define NWORDS 15 /* 15 * 64 = 960 >= 924 */

typedef struct {
    uint64_t w[NWORDS];
} MinorVec;

static uint64_t rng_state = 0x243f6a8885a308d3ULL;

static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

/* Precomputed minor index tables for m=6 */
static int minor_k[NMINORS];
static uint8_t minor_ridx[NMINORS][6];
static uint8_t minor_cidx[NMINORS][6];

static void init_minor_tables(void) {
    int masks_by_k[7][20];
    int cnt_by_k[7] = {0};
    for (int mask = 0; mask < 64; mask++) {
        int pc = __builtin_popcount((unsigned)mask);
        masks_by_k[pc][cnt_by_k[pc]++] = mask;
    }
    int idx = 0;
    for (int k = 0; k <= 6; k++) {
        for (int ri = 0; ri < cnt_by_k[k]; ri++) {
            int rm = masks_by_k[k][ri];
            uint8_t rarr[6] = {0};
            int rp = 0;
            for (int r = 0; r < 6; r++) if ((rm >> r) & 1) rarr[rp++] = (uint8_t)r;
            for (int ci = 0; ci < cnt_by_k[k]; ci++) {
                int cm = masks_by_k[k][ci];
                uint8_t carr[6] = {0};
                int cp = 0;
                for (int c = 0; c < 6; c++) if ((cm >> c) & 1) carr[cp++] = (uint8_t)c;
                minor_k[idx] = k;
                memcpy(minor_ridx[idx], rarr, 6);
                memcpy(minor_cidx[idx], carr, 6);
                idx++;
            }
        }
    }
}

static inline int det_small(uint8_t *a, int n) {
    for (int col = 0; col < n; col++) {
        uint8_t bit = (uint8_t)(1u << col);
        int piv = -1;
        for (int r = col; r < n; r++) {
            if (a[r] & bit) { piv = r; break; }
        }
        if (piv < 0) return 0;
        if (piv != col) { uint8_t t = a[col]; a[col] = a[piv]; a[piv] = t; }
        uint8_t pv = a[col];
        for (int r = col + 1; r < n; r++) {
            if (a[r] & bit) a[r] ^= pv;
        }
    }
    return 1;
}

static void compute_minor_vec(const uint8_t rows[6], MinorVec *out) {
    memset(out->w, 0, sizeof(out->w));
    for (int i = 0; i < NMINORS; i++) {
        int k = minor_k[i];
        int val = 0;
        if (k == 0) {
            val = 1;
        } else if (k == 1) {
            val = (rows[minor_ridx[i][0]] >> minor_cidx[i][0]) & 1;
        } else if (k == 2) {
            uint8_t r0 = rows[minor_ridx[i][0]];
            uint8_t r1 = rows[minor_ridx[i][1]];
            int c0 = minor_cidx[i][0], c1 = minor_cidx[i][1];
            val = (((r0 >> c0) & 1) & ((r1 >> c1) & 1)) ^
                  (((r0 >> c1) & 1) & ((r1 >> c0) & 1));
        } else {
            uint8_t sub[6];
            for (int ii = 0; ii < k; ii++) {
                uint8_t rw = rows[minor_ridx[i][ii]];
                uint8_t v = 0;
                for (int jj = 0; jj < k; jj++) {
                    if ((rw >> minor_cidx[i][jj]) & 1) v |= (uint8_t)(1u << jj);
                }
                sub[ii] = v;
            }
            val = det_small(sub, k);
        }
        if (val) out->w[i >> 6] |= (1ULL << (i & 63));
    }
}

static inline int vec_popcount(const MinorVec *v) {
    int s = 0;
    for (int i = 0; i < NWORDS; i++) s += __builtin_popcountll(v->w[i]);
    return s;
}

static inline void vec_xor_inplace(MinorVec *dst, const MinorVec *src) {
    for (int i = 0; i < NWORDS; i++) dst->w[i] ^= src->w[i];
}

/* Build canonical S20 (m=6, t=20) */
static void build_s20(uint8_t S20[20][6]) {
    static const uint8_t s20_rows[20][6] = {
        {0x08, 0x10, 0x20, 0x01, 0x02, 0x04},
        {0x09, 0x12, 0x24, 0x01, 0x02, 0x04},
        {0x10, 0x20, 0x18, 0x02, 0x04, 0x03},
        {0x14, 0x23, 0x1e, 0x02, 0x04, 0x03},
        {0x20, 0x18, 0x30, 0x04, 0x03, 0x06},
        {0x26, 0x1f, 0x35, 0x04, 0x03, 0x06},
        {0x18, 0x30, 0x38, 0x03, 0x06, 0x07},
        {0x1d, 0x31, 0x3a, 0x03, 0x06, 0x07},
        {0x30, 0x38, 0x28, 0x06, 0x07, 0x05},
        {0x32, 0x3c, 0x2b, 0x06, 0x07, 0x05},
        {0x38, 0x28, 0x08, 0x07, 0x05, 0x01},
        {0x3b, 0x2e, 0x0f, 0x07, 0x05, 0x01},
        {0x28, 0x08, 0x10, 0x05, 0x01, 0x02},
        {0x2f, 0x0d, 0x11, 0x05, 0x01, 0x02},
        {0x05, 0x00, 0x01, 0x08, 0x10, 0x20},
        {0x04, 0x02, 0x01, 0x08, 0x10, 0x20},
        {0x00, 0x06, 0x02, 0x08, 0x10, 0x20},
        {0x03, 0x07, 0x02, 0x08, 0x10, 0x20},
        {0x07, 0x07, 0x03, 0x08, 0x10, 0x20},
        {0x05, 0x04, 0x03, 0x08, 0x10, 0x20},
    };
    memcpy(S20, s20_rows, sizeof(s20_rows));
}

/* Z3 conjugation action: P = diag(C2, C2, C2) where C2 = [[0,1],[1,1]] */
static void apply_z3(const uint8_t in[6], uint8_t out[6]) {
    /* P * M * P^-1, where C2 = [[0,1],[1,1]] and C2^-1 = [[1,1],[1,0]] */
    uint8_t tmp[6];
    for (int b = 0; b < 3; b++) {
        tmp[2*b]     = in[2*b + 1];
        tmp[2*b + 1] = (uint8_t)(in[2*b] ^ in[2*b + 1]);
    }
    for (int r = 0; r < 6; r++) {
        uint8_t v = 0;
        for (int b = 0; b < 3; b++) {
            int c0 = (tmp[r] >> (2*b)) & 1;
            int c1 = (tmp[r] >> (2*b + 1)) & 1;
            /* multiply row [c0, c1] on right by [[1,1],[1,0]] -> [c0^c1, c0] */
            if (c0 ^ c1) v |= (uint8_t)(1u << (2*b));
            if (c0)      v |= (uint8_t)(1u << (2*b + 1));
        }
        out[r] = v;
    }
}

int main(void) {
    init_minor_tables();
    MinorVec target;
    memset(target.w, 0, sizeof(target.w));
    target.w[(NMINORS - 1) >> 6] |= (1ULL << ((NMINORS - 1) & 63));

    /* Sanity check S20 has 0/924 violations */
    uint8_t S20[20][6];
    build_s20(S20);
    MinorVec sum20 = target;
    for (int i = 0; i < 20; i++) {
        MinorVec mv;
        compute_minor_vec(S20[i], &mv);
        vec_xor_inplace(&sum20, &mv);
    }
    int v20 = vec_popcount(&sum20);
    printf("S20 sanity check: %d/924 violations\n", v20);
    if (v20 != 0) return 1;

    /* Probe 1: S20-minus-2 incremental 924-minor SA (16 restarts x 25000 steps) */
    int best_s20m2 = 924;
    for (int restart = 0; restart < 16; restart++) {
        uint8_t cur[18][6];
        MinorVec mv[18];
        int drop1 = (int)(xorshift64() % 20);
        int drop2 = (drop1 + 1 + (int)(xorshift64() % 19)) % 20;
        int p = 0;
        for (int i = 0; i < 20; i++) {
            if (i == drop1 || i == drop2) continue;
            memcpy(cur[p], S20[i], 6);
            p++;
        }
        MinorVec err = target;
        for (int i = 0; i < 18; i++) {
            compute_minor_vec(cur[i], &mv[i]);
            vec_xor_inplace(&err, &mv[i]);
        }
        int cur_e = vec_popcount(&err);
        if (cur_e < best_s20m2) best_s20m2 = cur_e;

        int steps = 25000;
        for (int st = 0; st < steps; st++) {
            int idx = (int)(xorshift64() % 18);
            int row = (int)(xorshift64() % 6);
            int bit = (int)(xorshift64() % 6);
            uint8_t cand[6];
            memcpy(cand, cur[idx], 6);
            cand[row] ^= (uint8_t)(1u << bit);
            MinorVec cmv;
            compute_minor_vec(cand, &cmv);

            MinorVec nerr = err;
            vec_xor_inplace(&nerr, &mv[idx]);
            vec_xor_inplace(&nerr, &cmv);
            int ne = vec_popcount(&nerr);

            double temp = 12.0 * pow(0.05 / 12.0, (double)st / (double)steps);
            int accept = (ne <= cur_e);
            if (!accept) {
                double prob = exp((double)(cur_e - ne) / temp);
                double u = (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
                if (u < prob) accept = 1;
            }
            if (accept) {
                memcpy(cur[idx], cand, 6);
                mv[idx] = cmv;
                err = nerr;
                cur_e = ne;
                if (cur_e < best_s20m2) best_s20m2 = cur_e;
                if (cur_e == 0) break;
            }
        }
        if (best_s20m2 == 0) break;
    }
    printf("Probe 1 (m=6, t=18 S20-minus-2 SA, 16x25k steps): best_viol=%d/924\n", best_s20m2);

    /* Probe 2: Z3 6-orbit (6 x 3 = 18) SA (16 restarts x 15000 steps) */
    int best_z3 = 924;
    for (int restart = 0; restart < 16; restart++) {
        uint8_t gen[6][6];
        MinorVec omv[6];
        MinorVec err = target;
        for (int o = 0; o < 6; o++) {
            for (int r = 0; r < 6; r++) gen[o][r] = (uint8_t)(xorshift64() & 0x3fu);
            uint8_t g1[6], g2[6];
            apply_z3(gen[o], g1);
            apply_z3(g1, g2);
            MinorVec m0, m1, m2;
            compute_minor_vec(gen[o], &m0);
            compute_minor_vec(g1, &m1);
            compute_minor_vec(g2, &m2);
            omv[o] = m0;
            vec_xor_inplace(&omv[o], &m1);
            vec_xor_inplace(&omv[o], &m2);
            vec_xor_inplace(&err, &omv[o]);
        }
        int cur_e = vec_popcount(&err);
        if (cur_e < best_z3) best_z3 = cur_e;

        int steps = 15000;
        for (int st = 0; st < steps; st++) {
            int o = (int)(xorshift64() % 6);
            int row = (int)(xorshift64() % 6);
            int bit = (int)(xorshift64() % 6);
            uint8_t cand[6], g1[6], g2[6];
            memcpy(cand, gen[o], 6);
            cand[row] ^= (uint8_t)(1u << bit);
            apply_z3(cand, g1);
            apply_z3(g1, g2);
            MinorVec m0, m1, m2, cmv;
            compute_minor_vec(cand, &m0);
            compute_minor_vec(g1, &m1);
            compute_minor_vec(g2, &m2);
            cmv = m0;
            vec_xor_inplace(&cmv, &m1);
            vec_xor_inplace(&cmv, &m2);

            MinorVec nerr = err;
            vec_xor_inplace(&nerr, &omv[o]);
            vec_xor_inplace(&nerr, &cmv);
            int ne = vec_popcount(&nerr);

            double temp = 15.0 * pow(0.05 / 15.0, (double)st / (double)steps);
            int accept = (ne <= cur_e);
            if (!accept) {
                double prob = exp((double)(cur_e - ne) / temp);
                double u = (double)(xorshift64() >> 11) * (1.0 / 9007199254740992.0);
                if (u < prob) accept = 1;
            }
            if (accept) {
                memcpy(gen[o], cand, 6);
                omv[o] = cmv;
                err = nerr;
                cur_e = ne;
                if (cur_e < best_z3) best_z3 = cur_e;
                if (cur_e == 0) break;
            }
        }
        if (best_z3 == 0) break;
    }
    printf("Probe 2 (m=6, t=18 Z3 6-orbit SA, 16x15k steps): best_viol=%d/924\n", best_z3);
    return 0;
}
