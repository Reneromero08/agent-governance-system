/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Break sqrt(2) Leap)
 * CORE_TARGET: Mechanism 3 -- Exact minimum t in Alt_4(F2) for general B, Alt_6(F2) Frobenius-orbit search, and Unbalanced (a,b) recurrence test
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int det_f2(const uint8_t *rows, int n) {
    uint8_t a[8];
    for (int i = 0; i < n; i++) a[i] = rows[i];
    for (int col = 0; col < n; col++) {
        uint8_t bit = (uint8_t)(1u << col);
        int piv = -1;
        for (int r = col; r < n; r++) if (a[r] & bit) { piv = r; break; }
        if (piv < 0) return 0;
        if (piv != col) { uint8_t t = a[col]; a[col] = a[piv]; a[piv] = t; }
        uint8_t pv = a[col];
        for (int r = col + 1; r < n; r++) if (a[r] & bit) a[r] ^= pv;
    }
    return 1;
}

static void make_alt_mat(int m, uint32_t mask, uint8_t *rows) {
    memset(rows, 0, (size_t)m);
    int bit = 0;
    for (int i = 0; i < m; i++)
        for (int j = i + 1; j < m; j++) {
            if ((mask >> bit) & 1u) {
                rows[i] |= (uint8_t)(1u << j);
                rows[j] |= (uint8_t)(1u << i);
            }
            bit++;
        }
}

/* Exact minimum t in Alt_4(F2) for GENERAL B in M_4(F2) */
static void exact_min_t_alt4(void) {
    int rmask[70], cmask[70], sz[70], cnt = 0, det_idx = -1;
    for (int k = 0; k <= 4; k++)
        for (int r = 0; r < 16; r++) if (__builtin_popcount((unsigned)r) == k)
            for (int c = 0; c < 16; c++) if (__builtin_popcount((unsigned)c) == k) {
                rmask[cnt] = r; cmask[cnt] = c; sz[cnt] = k;
                if (k == 4) det_idx = cnt;
                cnt++;
            }

    uint64_t lo[64] = {0}, hi[64] = {0};
    for (int m = 0; m < 64; m++) {
        uint8_t rows[8];
        make_alt_mat(4, (uint32_t)m, rows);
        for (int idx = 0; idx < 70; idx++) {
            int k = sz[idx], val = 1;
            if (k > 0) {
                uint8_t sub[8];
                int cpos[8] = {0}, cp = 0;
                for (int c = 0; c < 4; c++) if ((cmask[idx] >> c) & 1) cpos[cp++] = c;
                int rp = 0;
                for (int r = 0; r < 4; r++) if ((rmask[idx] >> r) & 1) {
                    uint8_t rw = rows[r], v = 0;
                    for (int j = 0; j < k; j++) if ((rw >> cpos[j]) & 1) v |= (uint8_t)(1u << j);
                    sub[rp++] = v;
                }
                val = det_f2(sub, k);
            }
            if (val) {
                if (idx < 64) lo[m] |= (1ULL << idx);
                else hi[m] |= (1ULL << (idx - 64));
            }
        }
    }

    uint64_t tlo = (det_idx < 64) ? (1ULL << det_idx) : 0ULL;
    uint64_t thi = (det_idx >= 64) ? (1ULL << (det_idx - 64)) : 0ULL;

    /* By translation invariance in Alt_4(F2), fix A_1 = 0 (mask 0)!!
       Wait: if {A_1..A_t} subset Alt_4 works for general B, then {A_1^A_1, ..., A_t^A_1} subset Alt_4 ALSO works!
       So we can fix A_1 = 0 and search for t-1 matrices summing to target ^ vec(0)! */
    uint64_t glo = tlo ^ lo[0], ghi = thi ^ hi[0];

    /* Check t = 2, 4, 6, 8 */
    int found[10] = {0};
    /* t=2: 1 mat */
    for (int a = 1; a < 64; a++) if (lo[a] == glo && hi[a] == ghi) found[2]++;
    /* t=4: 3 mats */
    for (int a = 1; a < 64; a++)
      for (int b = a + 1; b < 64; b++)
        for (int c = b + 1; c < 64; c++)
          if ((lo[a] ^ lo[b] ^ lo[c]) == glo && (hi[a] ^ hi[b] ^ hi[c]) == ghi) found[4]++;
    /* t=6: 5 mats */
    for (int a = 1; a < 64; a++)
      for (int b = a + 1; b < 64; b++) {
        uint64_t lab = lo[a] ^ lo[b] ^ glo, hab = hi[a] ^ hi[b] ^ ghi;
        for (int c = b + 1; c < 64; c++)
          for (int d = c + 1; d < 64; d++) {
            uint64_t lcd = lo[c] ^ lo[d] ^ lab, hcd = hi[c] ^ hi[d] ^ hab;
            for (int e = d + 1; e < 64; e++)
              if (lo[e] == lcd && hi[e] == hcd) found[6]++;
          }
      }

    /* t=8: 7 mats via MITM (3 mats + 4 mats? Better: check 4+3 using hash table of 3-tuples!) */
    int n3 = 63 * 62 * 61 / 6; /* 39711 */
    int hsz = 1 << 17;
    int *hh = (int *)malloc((size_t)hsz * sizeof(int));
    int *hn = (int *)malloc((size_t)n3 * sizeof(int));
    uint64_t *t3_lo = (uint64_t *)malloc((size_t)n3 * sizeof(uint64_t));
    uint64_t *t3_hi = (uint64_t *)malloc((size_t)n3 * sizeof(uint64_t));
    uint8_t *t3_max = (uint8_t *)malloc((size_t)n3);
    memset(hh, -1, (size_t)hsz * sizeof(int));
    int p = 0;
    for (int a = 1; a < 64; a++)
      for (int b = a + 1; b < 64; b++)
        for (int c = b + 1; c < 64; c++) {
          uint64_t l = lo[a] ^ lo[b] ^ lo[c];
          uint64_t h = hi[a] ^ hi[b] ^ hi[c];
          t3_lo[p] = l; t3_hi[p] = h; t3_max[p] = (uint8_t)c;
          uint64_t bkt = ((l ^ (h * 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL) >> (64 - 17);
          hn[p] = hh[bkt];
          hh[bkt] = p;
          p++;
        }
    for (int a = 1; a < 64 && !found[8]; a++)
      for (int b = a + 1; b < 64 && !found[8]; b++)
        for (int c = b + 1; c < 64 && !found[8]; c++)
          for (int d = c + 1; d < 64 && !found[8]; d++) {
            uint64_t nl = lo[a] ^ lo[b] ^ lo[c] ^ lo[d] ^ glo;
            uint64_t nh = hi[a] ^ hi[b] ^ hi[c] ^ hi[d] ^ ghi;
            uint64_t bkt = ((nl ^ (nh * 0x9e3779b97f4a7c15ULL)) * 0xbf58476d1ce4e5b9ULL) >> (64 - 17);
            for (int e = hh[bkt]; e >= 0; e = hn[e]) {
              if (t3_lo[e] == nl && t3_hi[e] == nh && t3_max[e] < a) {
                found[8]++;
                break;
              }
            }
          }

    /* Check t=10? Or find ONE solution by Gaussian elimination over the 64 columns! */
    printf("Alt_4(F2) for GENERAL B (exact, A1=0): t=2:%d, t=4:%d, t=6:%d, t=8:%d\n",
           found[2], found[4], found[6], found[8]);

    /* Also find a solution weight via RREF on 70x64 */
    /* We know rank=28, nullity=36; let's check if ANY solution has weight 10 or 12 via 1000 random linear combinations */
    free(hh); free(hn); free(t3_lo); free(t3_hi); free(t3_max);
}

/* Check exact minimum t for Sym_4(F2) or Alt_4(F2) via random nullspace search to see smallest weight */
static void alt4_min_weight_probe(void) {
    /* Build 70x64 matrix and solve for x in F_2^64 with M x = e_det */
    int rmask[70], cmask[70], sz[70], cnt = 0, det_idx = -1;
    for (int k = 0; k <= 4; k++)
        for (int r = 0; r < 16; r++) if (__builtin_popcount((unsigned)r) == k)
            for (int c = 0; c < 16; c++) if (__builtin_popcount((unsigned)c) == k) {
                rmask[cnt] = r; cmask[cnt] = c; sz[cnt] = k;
                if (k == 4) det_idx = cnt;
                cnt++;
            }
    uint64_t eq[70] = {0};
    uint8_t rhs[70] = {0};
    rhs[det_idx] = 1;
    for (int m = 0; m < 64; m++) {
        uint8_t rows[8];
        make_alt_mat(4, (uint32_t)m, rows);
        for (int idx = 0; idx < 70; idx++) {
            int k = sz[idx], val = 1;
            if (k > 0) {
                uint8_t sub[8];
                int cpos[8] = {0}, cp = 0;
                for (int c = 0; c < 4; c++) if ((cmask[idx] >> c) & 1) cpos[cp++] = c;
                int rp = 0;
                for (int r = 0; r < 4; r++) if ((rmask[idx] >> r) & 1) {
                    uint8_t rw = rows[r], v = 0;
                    for (int j = 0; j < k; j++) if ((rw >> cpos[j]) & 1) v |= (uint8_t)(1u << j);
                    sub[rp++] = v;
                }
                val = det_f2(sub, k);
            }
            if (val) eq[idx] |= (1ULL << m);
        }
    }
    /* RREF on 70x64 */
    int piv_col[70], rank = 0;
    int is_piv[64] = {0};
    for (int col = 0; col < 64 && rank < 70; col++) {
        int piv = -1;
        for (int r = rank; r < 70; r++) if ((eq[r] >> col) & 1ULL) { piv = r; break; }
        if (piv < 0) continue;
        uint64_t t = eq[rank]; eq[rank] = eq[piv]; eq[piv] = t;
        uint8_t tr = rhs[rank]; rhs[rank] = rhs[piv]; rhs[piv] = tr;
        for (int r = 0; r < 70; r++) {
            if (r != rank && ((eq[r] >> col) & 1ULL)) {
                eq[r] ^= eq[rank];
                rhs[r] ^= rhs[rank];
            }
        }
        piv_col[rank++] = col;
        is_piv[col] = 1;
    }
    uint64_t x0 = 0;
    for (int r = 0; r < rank; r++) if (rhs[r]) x0 |= (1ULL << piv_col[r]);
    uint64_t nullb[64];
    int n_null = 0;
    for (int col = 0; col < 64; col++) {
        if (is_piv[col]) continue;
        uint64_t v = (1ULL << col);
        for (int r = 0; r < rank; r++) if ((eq[r] >> col) & 1ULL) v |= (1ULL << piv_col[r]);
        nullb[n_null++] = v;
    }
    /* Local descent from 5000 random nullspace starts to find minimum Hamming weight in Alt_4(F2) */
    uint64_t st = 0x123456789abcdef0ULL;
    int best_w = 64;
    for (int tr = 0; tr < 2000; tr++) {
        uint64_t cur = x0;
        for (int i = 0; i < n_null; i++) {
            st ^= st << 13; st ^= st >> 7; st ^= st << 17;
            if (st & 1) cur ^= nullb[i];
        }
        int cw = __builtin_popcountll(cur);
        int improved = 1;
        while (improved) {
            improved = 0;
            for (int i = 0; i < n_null; i++) {
                int nw = __builtin_popcountll(cur ^ nullb[i]);
                if (nw < cw) { cur ^= nullb[i]; cw = nw; improved = 1; }
            }
        }
        if (cw < best_w) best_w = cw;
    }
    printf("Alt_4(F2) general-B RREF: rank=%d, nullity=%d, min_weight_found=%d (vs S8=8)\n",
           rank, n_null, best_w);
}

int main(void) {
    printf("=== MECHANISM 3 FOLLOW-UP: EXACT Alt_4(F2) MINIMUM WEIGHT ===\n");
    exact_min_t_alt4();
    alt4_min_weight_probe();
    return 0;
}
