/*
 * MOONSHOT_BRANCH: C-Wall 3 Strike (Break sqrt(2) Leap)
 * CORE_TARGET: Mechanism 1 -- Norm-Torus & Proper Multiplicative Subgroup Lifting (H subset F_{2^k}* of order N << 2^k) in 2x2 and 3x3 block matrices over F_2 and F_{2^k}
 * BRANCH_STATUS: OPEN
 *
 * Date: 2026-12-17
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- Finite Field F_{2^k} arithmetic for k in {2, 3, 4, 6} ---------------- */
typedef struct {
    int k;
    int size;       /* 2^k */
    uint16_t poly;  /* irreducible polynomial of degree k */
    uint16_t mul[64][64];
    uint16_t sq[64];
    uint16_t pow2[8][64]; /* pow2[s][x] = x^(2^s) */
} GF;

static void gf_init(GF *g, int k, uint16_t poly) {
    g->k = k;
    g->size = 1 << k;
    g->poly = poly;
    for (int a = 0; a < g->size; a++) {
        for (int b = 0; b < g->size; b++) {
            uint16_t res = 0;
            uint16_t aa = (uint16_t)a;
            uint16_t bb = (uint16_t)b;
            for (int i = 0; i < k; i++) {
                if (bb & 1) res ^= aa;
                bb >>= 1;
                uint16_t carry = aa & (uint16_t)(1u << (k - 1));
                aa <<= 1;
                if (carry) aa ^= poly;
            }
            g->mul[a][b] = res;
        }
    }
    for (int a = 0; a < g->size; a++) {
        g->sq[a] = g->mul[a][a];
        g->pow2[0][a] = (uint16_t)a;
    }
    for (int s = 1; s < k; s++) {
        for (int a = 0; a < g->size; a++) {
            g->pow2[s][a] = g->sq[g->pow2[s - 1][a]];
        }
    }
}

static uint64_t rng_state = 0x243f6a8885a308d3ULL;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

/* ---------------- Dynamic GF(2) Linear Basis for up to MAX_BITS ---------------- */
#define MAX_WORDS 128  /* up to 8192 bits */

typedef struct {
    int nbits;
    int nwords;
    int rank;
    int piv_col[MAX_WORDS * 64];
    uint64_t *basis; /* rank * nwords */
} F2Basis;

static void f2b_init(F2Basis *b, int nbits) {
    b->nbits = nbits;
    b->nwords = (nbits + 63) / 64;
    if (b->nwords > MAX_WORDS) {
        fprintf(stderr, "nbits=%d exceeds MAX_WORDS*64\n", nbits);
        exit(1);
    }
    b->rank = 0;
    b->basis = (uint64_t *)malloc((size_t)nbits * (size_t)b->nwords * sizeof(uint64_t));
    if (!b->basis) { fprintf(stderr, "OOM\n"); exit(1); }
}

static void f2b_free(F2Basis *b) {
    free(b->basis);
    b->basis = NULL;
}

static int f2b_first_bit(const uint64_t *v, int nwords) {
    for (int w = 0; w < nwords; w++) {
        if (v[w]) return (w << 6) + __builtin_ctzll(v[w]);
    }
    return -1;
}

static int f2b_reduce(const F2Basis *b, uint64_t *v) {
    int nw = b->nwords;
    for (int i = 0; i < b->rank; i++) {
        int pc = b->piv_col[i];
        if ((v[pc >> 6] >> (pc & 63)) & 1ULL) {
            const uint64_t *row = b->basis + (size_t)i * (size_t)nw;
            for (int w = 0; w < nw; w++) v[w] ^= row[w];
        }
    }
    return f2b_first_bit(v, nw);
}

static int f2b_add(F2Basis *b, const uint64_t *vin) {
    uint64_t tmp[MAX_WORDS];
    memcpy(tmp, vin, (size_t)b->nwords * sizeof(uint64_t));
    int p = f2b_reduce(b, tmp);
    if (p < 0) return 0;
    uint64_t *dst = b->basis + (size_t)b->rank * (size_t)b->nwords;
    memcpy(dst, tmp, (size_t)b->nwords * sizeof(uint64_t));
    b->piv_col[b->rank] = p;
    b->rank++;
    return 1;
}

static int f2b_in_span(const F2Basis *b, const uint64_t *vin) {
    uint64_t tmp[MAX_WORDS];
    memcpy(tmp, vin, (size_t)b->nwords * sizeof(uint64_t));
    return f2b_reduce(b, tmp) < 0;
}

/* ---------------- r=2 Minor Table for a single 2x2 matrix over F_{2^k} ----------------
 * 6 slot states for (I_s, J_s) with |I_s| = |J_s|:
 *   0: I={}, J={}     -> complement {0,1}x{0,1} -> det(C)
 *   1: I={0}, J={0}   -> complement {1}x{1}     -> c11
 *   2: I={0}, J={1}   -> complement {1}x{0}     -> c10
 *   3: I={1}, J={0}   -> complement {0}x{1}     -> c01
 *   4: I={1}, J={1}   -> complement {0}x{0}     -> c00
 *   5: I={0,1},J={0,1}-> complement {}x{}       -> 1
 */
static const int R2_I_MASK[6] = {0, 1, 1, 2, 2, 3};
static const int R2_J_MASK[6] = {0, 1, 2, 1, 2, 3};

static void r2_slot_vals(const GF *g, uint16_t c00, uint16_t c01, uint16_t c10, uint16_t c11,
                         uint16_t out[6]) {
    out[0] = g->mul[c00][c11] ^ g->mul[c01][c10];
    out[1] = c11;
    out[2] = c10;
    out[3] = c01;
    out[4] = c00;
    out[5] = 1;
}

/* Audit r=2 over F_{2^k} with subgroup order N | (2^k - 1), exponents a=(a0,a1), b=(b0,b1) */
typedef struct {
    int k;
    int N;
    int a[2], b[2];
    int total_slots;       /* 6^k */
    int surviving_coords;  /* # of (I,J) with E == 0 mod N */
    int frob_reps;         /* # of Frobenius-orbit reps of surviving (I,J) */
    int nbits;             /* effective F2 equations */
    int rank_f2;           /* rank of C in M_2(F_2) */
    int exact1_f2;
    int schur_f2;
    int rank_f2k;          /* rank of C in M_2(F_{2^k}) */
    int exact1_f2k;
    int schur_f2k;
    int det_coupled_count; /* # of non-empty surviving coords with same F2 minor as det */
} R2AuditResult;

static int encode_r2_tuple(const int st[6], int k) {
    int idx = 0;
    for (int s = k - 1; s >= 0; s--) idx = idx * 6 + st[s];
    return idx;
}

static void decode_r2_tuple(int idx, int k, int st[6]) {
    for (int s = 0; s < k; s++) { st[s] = idx % 6; idx /= 6; }
}

static int frob_shift_r2(int idx, int k) {
    int st[6], st2[6];
    decode_r2_tuple(idx, k, st);
    for (int s = 0; s < k; s++) st2[(s + 1) % k] = st[s];
    return encode_r2_tuple(st2, k);
}

static R2AuditResult audit_r2_subgroup(const GF *g, int N, int a0, int a1, int b0, int b1, int sample_f2k) {
    R2AuditResult res;
    memset(&res, 0, sizeof(res));
    int k = g->k;
    res.k = k; res.N = N;
    res.a[0] = a0; res.a[1] = a1; res.b[0] = b0; res.b[1] = b1;

    int total = 1;
    for (int s = 0; s < k; s++) total *= 6;
    res.total_slots = total;

    int *surv_idx = (int *)malloc((size_t)total * sizeof(int));
    int *rep_idx = (int *)malloc((size_t)total * sizeof(int));
    int *rep_orbit_len = (int *)malloc((size_t)total * sizeof(int));
    int n_surv = 0, n_rep = 0;

    int det_rep = -1, schur_b22_rep = -1;
    int schur_b22_tuple = 0;
    {
        int st[6];
        for (int s = 0; s < k; s++) st[s] = 4; /* I={1}, J={1} -> complement {0}x{0} -> B22 minor! */
        schur_b22_tuple = encode_r2_tuple(st, k);
    }

    for (int idx = 0; idx < total; idx++) {
        int st[6];
        decode_r2_tuple(idx, k, st);
        int E = 0;
        for (int s = 0; s < k; s++) {
            int im = R2_I_MASK[st[s]];
            int jm = R2_J_MASK[st[s]];
            int w = 0;
            if (im & 1) w += a0;
            if (im & 2) w += a1;
            if (jm & 1) w += b0;
            if (jm & 2) w += b1;
            E = (E + w * (1 << s)) % N;
        }
        if (E == 0) {
            surv_idx[n_surv++] = idx;
            /* Check if canonical Frobenius rep */
            int cur = idx, mn = idx, olen = 0;
            for (int t = 0; t < k; t++) {
                cur = frob_shift_r2(cur, k);
                if (cur < mn) mn = cur;
                if (cur == idx && olen == 0) olen = t + 1;
            }
            if (mn == idx) {
                if (idx == 0) det_rep = n_rep;
                if (idx == schur_b22_tuple) schur_b22_rep = n_rep;
                rep_idx[n_rep] = idx;
                rep_orbit_len[n_rep] = olen;
                n_rep++;
            }
        }
    }
    res.surviving_coords = n_surv;
    res.frob_reps = n_rep;

    /* For each Frobenius rep of orbit length d, the value lies in F_{2^d} (d bits) */
    /* Simpler & exact: use k bits per rep (or d bits if we want; k bits is still exact over F2!) */
    int *rep_bit_off = (int *)malloc((size_t)(n_rep + 1) * sizeof(int));
    int nbits = 0;
    for (int r = 0; r < n_rep; r++) {
        rep_bit_off[r] = nbits;
        nbits += k;
    }
    res.nbits = nbits;

    if (nbits > MAX_WORDS * 64) {
        fprintf(stderr, "Skipping k=%d N=%d: nbits=%d > %d\n", k, N, nbits, MAX_WORDS * 64);
        free(surv_idx); free(rep_idx); free(rep_orbit_len); free(rep_bit_off);
        return res;
    }

    int nw = (nbits + 63) / 64;
    uint64_t target_det[MAX_WORDS] = {0};
    uint64_t target_schur[MAX_WORDS] = {0};
    /* Constant 1 in F_{2^k} has bit 0 set */
    if (det_rep >= 0) {
        int b = rep_bit_off[det_rep];
        target_det[b >> 6] |= (1ULL << (b & 63));
        target_schur[b >> 6] |= (1ULL << (b & 63));
    }
    if (schur_b22_rep >= 0) {
        int b = rep_bit_off[schur_b22_rep];
        target_schur[b >> 6] |= (1ULL << (b & 63));
    }

    /* 1. Test C in M_2(F_2) (all 16 matrices) */
    F2Basis bf2;
    f2b_init(&bf2, nbits);
    uint64_t vec[MAX_WORDS];
    for (int mask = 0; mask < 16; mask++) {
        uint16_t c00 = (uint16_t)((mask >> 0) & 1);
        uint16_t c01 = (uint16_t)((mask >> 1) & 1);
        uint16_t c10 = (uint16_t)((mask >> 2) & 1);
        uint16_t c11 = (uint16_t)((mask >> 3) & 1);
        uint16_t sv[6];
        r2_slot_vals(g, c00, c01, c10, c11, sv);
        memset(vec, 0, (size_t)nw * sizeof(uint64_t));
        for (int r = 0; r < n_rep; r++) {
            int st[6];
            decode_r2_tuple(rep_idx[r], k, st);
            uint16_t prod = 1;
            for (int s = 0; s < k; s++) prod = g->mul[prod][sv[st[s]]];
            if (prod) {
                int off = rep_bit_off[r];
                for (int bit = 0; bit < k; bit++) {
                    if ((prod >> bit) & 1) vec[(off + bit) >> 6] |= (1ULL << ((off + bit) & 63));
                }
            }
        }
        f2b_add(&bf2, vec);
    }
    res.rank_f2 = bf2.rank;
    res.exact1_f2 = f2b_in_span(&bf2, target_det);
    res.schur_f2 = (schur_b22_rep >= 0) ? f2b_in_span(&bf2, target_schur) : 0;
    f2b_free(&bf2);

    /* 2. Test C in M_2(F_{2^k}) */
    F2Basis bf2k;
    f2b_init(&bf2k, nbits);
    int all_count = 1;
    for (int i = 0; i < 4; i++) all_count *= g->size;
    int do_exhaustive = (all_count <= sample_f2k);
    int iters = do_exhaustive ? all_count : sample_f2k;

    for (int it = 0; it < iters; it++) {
        uint16_t c00, c01, c10, c11;
        if (do_exhaustive) {
            int tmp = it;
            c00 = (uint16_t)(tmp & (g->size - 1)); tmp >>= k;
            c01 = (uint16_t)(tmp & (g->size - 1)); tmp >>= k;
            c10 = (uint16_t)(tmp & (g->size - 1)); tmp >>= k;
            c11 = (uint16_t)(tmp & (g->size - 1));
        } else {
            uint64_t r = xorshift64();
            c00 = (uint16_t)((r >> 0) & (g->size - 1));
            c01 = (uint16_t)((r >> 8) & (g->size - 1));
            c10 = (uint16_t)((r >> 16) & (g->size - 1));
            c11 = (uint16_t)((r >> 24) & (g->size - 1));
        }
        uint16_t sv[6];
        r2_slot_vals(g, c00, c01, c10, c11, sv);
        uint16_t sv_s[6][6];
        for (int s = 0; s < k; s++) {
            for (int t = 0; t < 6; t++) sv_s[s][t] = g->pow2[s][sv[t]];
        }
        memset(vec, 0, (size_t)nw * sizeof(uint64_t));
        for (int r = 0; r < n_rep; r++) {
            int st[6];
            decode_r2_tuple(rep_idx[r], k, st);
            uint16_t prod = 1;
            for (int s = 0; s < k; s++) {
                prod = g->mul[prod][sv_s[s][st[s]]];
                if (!prod) break;
            }
            if (prod) {
                int off = rep_bit_off[r];
                for (int bit = 0; bit < k; bit++) {
                    if ((prod >> bit) & 1) vec[(off + bit) >> 6] |= (1ULL << ((off + bit) & 63));
                }
            }
        }
        f2b_add(&bf2k, vec);
        if (bf2k.rank == nbits) break;
    }
    res.rank_f2k = bf2k.rank;
    res.exact1_f2k = f2b_in_span(&bf2k, target_det);
    res.schur_f2k = (schur_b22_rep >= 0) ? f2b_in_span(&bf2k, target_schur) : 0;
    f2b_free(&bf2k);

    free(surv_idx); free(rep_idx); free(rep_orbit_len); free(rep_bit_off);
    return res;
}

/* ---------------- r=3 Norm-Torus Audit for k=4, N=5 (m=12) and k=4, N=3 ----------------
 * 20 slot states for 3x3 matrix:
 *   0: |I|=0 (1)  -> det(C)
 *   1..9: |I|=1 (9) -> 2x2 cofactors
 *   10..18: |I|=2 (9) -> 1x1 entries
 *   19: |I|=3 (1) -> 1
 */
static int R3_I_MASK[20], R3_J_MASK[20];
static void init_r3_masks(void) {
    int idx = 0;
    R3_I_MASK[idx] = 0; R3_J_MASK[idx] = 0; idx++;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            R3_I_MASK[idx] = (1 << i); R3_J_MASK[idx] = (1 << j); idx++;
        }
    int pairs[3] = {3, 5, 6};
    for (int ii = 0; ii < 3; ii++)
        for (int jj = 0; jj < 3; jj++) {
            R3_I_MASK[idx] = pairs[ii]; R3_J_MASK[idx] = pairs[jj]; idx++;
        }
    R3_I_MASK[idx] = 7; R3_J_MASK[idx] = 7; idx++;
}

static void r3_slot_vals(const GF *g, const uint16_t c[3][3], uint16_t out[20]) {
    /* 0: det(C) */
    uint16_t d0 = g->mul[c[1][1]][c[2][2]] ^ g->mul[c[1][2]][c[2][1]];
    uint16_t d1 = g->mul[c[1][0]][c[2][2]] ^ g->mul[c[1][2]][c[2][0]];
    uint16_t d2 = g->mul[c[1][0]][c[2][1]] ^ g->mul[c[1][1]][c[2][0]];
    out[0] = g->mul[c[0][0]][d0] ^ g->mul[c[0][1]][d1] ^ g->mul[c[0][2]][d2];
    /* 1..9: |I|=1, complement is 2x2 minor */
    int idx = 1;
    for (int i = 0; i < 3; i++) {
        int r0 = (i == 0) ? 1 : 0;
        int r1 = (i == 2) ? 1 : 2;
        for (int j = 0; j < 3; j++) {
            int c0 = (j == 0) ? 1 : 0;
            int c1 = (j == 2) ? 1 : 2;
            out[idx++] = g->mul[c[r0][c0]][c[r1][c1]] ^ g->mul[c[r0][c1]][c[r1][c0]];
        }
    }
    /* 10..18: |I|=2, complement is 1x1 entry */
    int comp[3] = {2, 1, 0}; /* complement of {0,1}=3 is 2, {0,2}=5 is 1, {1,2}=6 is 0 */
    for (int ii = 0; ii < 3; ii++)
        for (int jj = 0; jj < 3; jj++)
            out[idx++] = c[comp[ii]][comp[jj]];
    /* 19: 1 */
    out[19] = 1;
}

static void audit_r3_norm_torus_k4(const GF *g, int N, int a0, int a1, int a2, int b0, int b1, int b2) {
    /* Check C in M_3(F_2) (512 mats) at k=4, N=5 or N=3 (m=12):
       Wait: for M_3(F_2), each surviving (I,J) gives a 1-bit value (in F_2) because C^(s)=C!
       Even better, we can group by multiset of slot states or just use Frobenius reps (1 bit each)! */
    int k = 4;
    int total = 20 * 20 * 20 * 20; /* 160000 */
    int a[3] = {a0, a1, a2}, b[3] = {b0, b1, b2};
    int w_slot[20];
    for (int t = 0; t < 20; t++) {
        int w = 0;
        for (int i = 0; i < 3; i++) if ((R3_I_MASK[t] >> i) & 1) w += a[i];
        for (int j = 0; j < 3; j++) if ((R3_J_MASK[t] >> j) & 1) w += b[j];
        w_slot[t] = w % N;
    }

    /* Deduplicate by sorted multiset of 4 slot states (since C in M_3(F_2) gives prod_s sv[st[s]]) */
    /* Map each surviving 4-tuple to its sorted 4-tuple key in [0, 160000) */
    uint8_t *seen = (uint8_t *)calloc((size_t)total, 1);
    int *keys = (int *)malloc((size_t)total * sizeof(int));
    int n_keys = 0, n_surv = 0;
    int det_key = -1, schur_key = -1;
    int schur_tuple = 10 + 10 * 20 + 10 * 400 + 10 * 8000; /* I={0,1}, J={0,1} -> complement {2}x{2} -> B33? Wait: I={2},J={2} is 9! */
    /* Wait: B33 minor has I={2}, J={2} (state 9) -> complement {0,1}x{0,1} (2x2 minor of C)! */
    schur_tuple = 9 + 9 * 20 + 9 * 400 + 9 * 8000;

    for (int s0 = 0; s0 < 20; s0++)
      for (int s1 = 0; s1 < 20; s1++)
        for (int s2 = 0; s2 < 20; s2++)
          for (int s3 = 0; s3 < 20; s3++) {
              int E = (w_slot[s0] * 1 + w_slot[s1] * 2 + w_slot[s2] * 4 + w_slot[s3] * 8) % N;
              if (E != 0) continue;
              n_surv++;
              int arr[4] = {s0, s1, s2, s3};
              /* bubble sort 4 elems */
              for (int p = 0; p < 3; p++)
                  for (int q = p + 1; q < 4; q++)
                      if (arr[p] > arr[q]) { int t = arr[p]; arr[p] = arr[q]; arr[q] = t; }
              int key = arr[0] + 20 * (arr[1] + 20 * (arr[2] + 20 * arr[3]));
              if (!seen[key]) {
                  seen[key] = 1;
                  if (key == 0) det_key = n_keys;
                  if (key == schur_tuple) schur_key = n_keys;
                  keys[n_keys++] = key;
              }
          }

    /* Check feasibility in M_3(F_2) (512 mats) */
    if (n_keys <= MAX_WORDS * 64) {
        F2Basis bf2;
        f2b_init(&bf2, n_keys);
        int nw = bf2.nwords;
        uint64_t vec[MAX_WORDS];
        uint64_t t_det[MAX_WORDS] = {0}, t_schur[MAX_WORDS] = {0};
        if (det_key >= 0) {
            t_det[det_key >> 6] |= (1ULL << (det_key & 63));
            t_schur[det_key >> 6] |= (1ULL << (det_key & 63));
        }
        if (schur_key >= 0) t_schur[schur_key >> 6] |= (1ULL << (schur_key & 63));

        for (int mask = 0; mask < 512; mask++) {
            uint16_t c[3][3];
            for (int i = 0; i < 3; i++)
                for (int j = 0; j < 3; j++)
                    c[i][j] = (uint16_t)((mask >> (3 * i + j)) & 1);
            uint16_t sv[20];
            r3_slot_vals(g, c, sv);
            memset(vec, 0, (size_t)nw * sizeof(uint64_t));
            for (int idx = 0; idx < n_keys; idx++) {
                int key = keys[idx];
                int t0 = key % 20; key /= 20;
                int t1 = key % 20; key /= 20;
                int t2 = key % 20; key /= 20;
                int t3 = key % 20;
                if (sv[t0] & sv[t1] & sv[t2] & sv[t3]) {
                    vec[idx >> 6] |= (1ULL << (idx & 63));
                }
            }
            f2b_add(&bf2, vec);
        }
        int ex1 = f2b_in_span(&bf2, t_det);
        int sch = (schur_key >= 0) ? f2b_in_span(&bf2, t_schur) : 0;
        printf("  r=3 k=%d (m=12) N=%2d a=(%d,%d,%d) b=(%d,%d,%d): surv=%5d uniq_mset=%4d | M3(F2) rank=%3d exact1=%d schur=%d\n",
               k, N, a0, a1, a2, b0, b1, b2, n_surv, n_keys, bf2.rank, ex1, sch);
        f2b_free(&bf2);
    } else {
        printf("  r=3 k=%d N=%d: uniq_mset=%d too large\n", k, N, n_keys);
    }
    free(seen);
    free(keys);
}

int main(void) {
    init_r3_masks();
    GF gf4, gf8, gf16, gf64;
    gf_init(&gf4,  2, 0x7);  /* x^2 + x + 1 */
    gf_init(&gf8,  3, 0xb);  /* x^3 + x + 1 */
    gf_init(&gf16, 4, 0x13); /* x^4 + x + 1 */
    gf_init(&gf64, 6, 0x43); /* x^6 + x + 1 */

    printf("=== MECHANISM 1: NORM-TORUS & PROPER SUBGROUP LIFTING AUDIT ===\n\n");

    printf("--- Part 1A: r=2 Control (Full Group N = 2^k - 1) ---\n");
    {
        R2AuditResult r3 = audit_r2_subgroup(&gf8, 7, 1, 0, 1, 0, 10000);
        printf("  r=2 k=3 (m= 6) N= 7 [full] a=(1,0) b=(1,0): surv=%4d reps=%4d bits=%4d | M2(F2): rank=%2d ex1=%d schur=%d | M2(F8):  rank=%4d ex1=%d schur=%d\n",
               r3.surviving_coords, r3.frob_reps, r3.nbits, r3.rank_f2, r3.exact1_f2, r3.schur_f2, r3.rank_f2k, r3.exact1_f2k, r3.schur_f2k);
        R2AuditResult r4 = audit_r2_subgroup(&gf16, 15, 1, 0, 1, 0, 65536);
        printf("  r=2 k=4 (m= 8) N=15 [full] a=(1,0) b=(1,0): surv=%4d reps=%4d bits=%4d | M2(F2): rank=%2d ex1=%d schur=%d | M2(F16): rank=%4d ex1=%d schur=%d\n",
               r4.surviving_coords, r4.frob_reps, r4.nbits, r4.rank_f2, r4.exact1_f2, r4.schur_f2, r4.rank_f2k, r4.exact1_f2k, r4.schur_f2k);
    }

    printf("\n--- Part 1B: r=2 k=4 (m=8) Norm-1 Torus N=5 (l=2) & Index-5 Subgroup N=3 (All Exponent Tuples) ---\n");
    int N_list_k4[2] = {5, 3};
    for (int ni = 0; ni < 2; ni++) {
        int N = N_list_k4[ni];
        int any_ex1_f2 = 0, any_sch_f2 = 0, any_ex1_f2k = 0, any_sch_f2k = 0;
        int tested = 0;
        for (int a0 = 0; a0 < N; a0++) {
            for (int a1 = 0; a1 < N; a1++) {
                if (a0 == 0 && a1 == 0) continue;
                for (int b0 = 0; b0 < N; b0++) {
                    for (int b1 = 0; b1 < N; b1++) {
                        /* Symmetry: normalize a0 >= a1, and at least one of a,b nonzero */
                        if (a0 < a1) continue;
                        if (b0 == 0 && b1 == 0 && a1 == 0) continue;
                        /* Only test representative tuples to keep output crisp, plus full scan */
                        R2AuditResult r = audit_r2_subgroup(&gf16, N, a0, a1, b0, b1, 8000);
                        tested++;
                        if (r.exact1_f2) any_ex1_f2++;
                        if (r.schur_f2) any_sch_f2++;
                        if (r.exact1_f2k) any_ex1_f2k++;
                        if (r.schur_f2k) any_sch_f2k++;
                        if (r.exact1_f2 || r.schur_f2 || r.exact1_f2k || r.schur_f2k ||
                            (a0 == 1 && a1 == 0 && b0 == 1 && b1 == 0) ||
                            (a0 == 1 && a1 == 0 && b0 == 2 % N && b1 == 0) ||
                            (a0 == 1 && a1 == 0 && b0 == 0 && b1 == 1)) {
                            printf("  k=4 (m=8) N=%d a=(%d,%d) b=(%d,%d): surv=%3d reps=%3d bits=%4d | M2(F2): r=%2d ex1=%d sch=%d | M2(F16): r=%4d ex1=%d sch=%d\n",
                                   N, a0, a1, b0, b1, r.surviving_coords, r.frob_reps, r.nbits,
                                   r.rank_f2, r.exact1_f2, r.schur_f2, r.rank_f2k, r.exact1_f2k, r.schur_f2k);
                        }
                    }
                }
            }
        }
        printf("  SUMMARY k=4 N=%d: tested=%d tuples | M2(F2) ex1=%d schur=%d | M2(F16) ex1=%d schur=%d\n",
               N, tested, any_ex1_f2, any_sch_f2, any_ex1_f2k, any_sch_f2k);
    }

    printf("\n--- Part 1C: r=2 k=6 (m=12) Norm-1 Torus N=9 (l=3) & Index-q Subgroups N=21 (q=3), N=7 (q=9) ---\n");
    {
        int tuples[][4] = {
            {1, 0, 1, 0},
            {1, 0, 2, 0},
            {1, 0, 0, 1},
            {1, 2, 1, 0},
            {1, 0, 3, 0},
            {1, 1, 1, 0}
        };
        int Ns[3] = {9, 21, 7};
        for (int ni = 0; ni < 3; ni++) {
            int N = Ns[ni];
            for (int ti = 0; ti < 6; ti++) {
                int a0 = tuples[ti][0] % N, a1 = tuples[ti][1] % N;
                int b0 = tuples[ti][2] % N, b1 = tuples[ti][3] % N;
                /* Check nbits first: for N=9, 46656/9 = 5184 surv, /6 = 864 reps, *6 = 5184 bits <= 8192! */
                R2AuditResult r = audit_r2_subgroup(&gf64, N, a0, a1, b0, b1, 12000);
                printf("  k=6 (m=12) N=%2d a=(%d,%d) b=(%d,%d): surv=%4d reps=%4d bits=%4d | M2(F2): r=%2d ex1=%d sch=%d | M2(F64): r=%4d ex1=%d sch=%d\n",
                       N, a0, a1, b0, b1, r.surviving_coords, r.frob_reps, r.nbits,
                       r.rank_f2, r.exact1_f2, r.schur_f2, r.rank_f2k, r.exact1_f2k, r.schur_f2k);
            }
        }
    }

    printf("\n--- Part 1D: r=3 k=4 (m=12) Norm-1 Torus N=5 & Index-5 Subgroup N=3 (M_3(F_2)) ---\n");
    {
        int r3_tuples[][6] = {
            {1, 1, 0, 1, 1, 0},
            {1, 2, 0, 1, 2, 0},
            {1, 2, 0, 1, 0, 0},
            {1, 2, 3, 1, 2, 3},
            {1, 1, 0, 1, 0, 0},
            {1, 0, 0, 1, 0, 0}
        };
        for (int ti = 0; ti < 6; ti++) {
            audit_r3_norm_torus_k4(&gf16, 5,
                r3_tuples[ti][0] % 5, r3_tuples[ti][1] % 5, r3_tuples[ti][2] % 5,
                r3_tuples[ti][3] % 5, r3_tuples[ti][4] % 5, r3_tuples[ti][5] % 5);
        }
        for (int ti = 0; ti < 4; ti++) {
            audit_r3_norm_torus_k4(&gf16, 3,
                r3_tuples[ti][0] % 3, r3_tuples[ti][1] % 3, r3_tuples[ti][2] % 3,
                r3_tuples[ti][3] % 3, r3_tuples[ti][4] % 3, r3_tuples[ti][5] % 3);
        }
    }

    return 0;
}
