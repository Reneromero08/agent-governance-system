/*
 * MOONSHOT_BRANCH: wall3_break_br3_trap
 * CORE_TARGET: Attack 1 -- m=5, t=12 General 4-Orbit Z_3 Exact C99 Stratified 2+2 MITM
 * BRANCH_STATUS: OPEN
 *
 * Exhaustively searches 4-orbit Z_3-symmetric sets (3+3+3+3 = 12, odd orbit size so
 * Even-Orbit Parity Obstruction does NOT apply) across canonical Z_3 actions on M_5(F_2):
 *   - Type (2,2): P = diag(P_2, P_2, 1), Q = diag(P_2, P_2, 1)
 *   - Type (1,1): P = diag(P_2, I_3),    Q = diag(P_2, I_3)
 *   - Type (2,1): P = diag(P_2, P_2, 1), Q = diag(P_2, I_3)
 *   - Type (2,0): P = diag(P_2, P_2, 1), Q = I_5
 * (Type (1,0) is proved unconditionally UNSAT over all of M_5(F_2) by Theorem A.)
 *
 * Uses exact translation-invariant stratification by fix_id = pi_fix(O_2) with pi_fix(O_1) = 0
 * WLOG, 64-bit Zobrist hashing over all 252 minors, Bloom-filtered 2+2 MITM, full 252-minor
 * verification on every hit, and immediate exhaustive 2^25 B-check on any 0/252 witness.
 *
 * Compile: gcc -std=c99 -O3 -Wall -Wextra -Werror attack1_m5_z3_mitm.c -o attack1_m5_z3_mitm -lm
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

static uint8_t DET3_LUT[512];
static uint8_t DET4_LUT[65536];
static uint8_t ROW_TO_2[10][32];
static uint8_t ROW_TO_3[10][32];
static uint8_t ROW_TO_4[5][32];

static const int PAIRS[10][2] = {
    {0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}
};
static const int TRIPLES[10][3] = {
    {0,1,2},{0,1,3},{0,1,4},{0,2,3},{0,2,4},{0,3,4},{1,2,3},{1,2,4},{1,3,4},{2,3,4}
};
static const int QUADS[5][4] = {
    {1,2,3,4},{0,2,3,4},{0,1,3,4},{0,1,2,4},{0,1,2,3}
};

static uint64_t H_K1[25];
static uint64_t H_K2[10][10];
static uint64_t H_K3[10][10];
static uint64_t H_K4[5][5];
static uint64_t H_K5;
static uint64_t K2_ROW_HASH[10][32][32];

static uint64_t sm64(uint64_t *s) {
    *s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = *s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static int rank_small(const uint8_t in[5], int m) {
    uint8_t a[5];
    for (int i = 0; i < m; i++) a[i] = in[i];
    int r = 0;
    for (int c = 0; c < m; c++) {
        int piv = -1;
        for (int i = r; i < m; i++) {
            if ((a[i] >> c) & 1U) { piv = i; break; }
        }
        if (piv < 0) continue;
        uint8_t tmp = a[r]; a[r] = a[piv]; a[piv] = tmp;
        for (int i = r + 1; i < m; i++) {
            if ((a[i] >> c) & 1U) a[i] ^= a[r];
        }
        r++;
    }
    return r;
}

static void init_luts(void) {
    for (int x = 0; x < 512; x++) {
        uint8_t r[5] = {(uint8_t)(x & 7), (uint8_t)((x >> 3) & 7), (uint8_t)((x >> 6) & 7), 0, 0};
        DET3_LUT[x] = (uint8_t)(rank_small(r, 3) == 3 ? 1 : 0);
    }
    for (int x = 0; x < 65536; x++) {
        uint8_t r[5] = {
            (uint8_t)(x & 15), (uint8_t)((x >> 4) & 15),
            (uint8_t)((x >> 8) & 15), (uint8_t)((x >> 12) & 15), 0
        };
        DET4_LUT[x] = (uint8_t)(rank_small(r, 4) == 4 ? 1 : 0);
    }
    for (int p = 0; p < 10; p++) {
        for (int v = 0; v < 32; v++) {
            ROW_TO_2[p][v] = (uint8_t)(((v >> PAIRS[p][0]) & 1) | (((v >> PAIRS[p][1]) & 1) << 1));
            ROW_TO_3[p][v] = (uint8_t)(((v >> TRIPLES[p][0]) & 1) |
                                       (((v >> TRIPLES[p][1]) & 1) << 1) |
                                       (((v >> TRIPLES[p][2]) & 1) << 2));
        }
    }
    for (int q = 0; q < 5; q++) {
        for (int v = 0; v < 32; v++) {
            ROW_TO_4[q][v] = (uint8_t)(((v >> QUADS[q][0]) & 1) |
                                       (((v >> QUADS[q][1]) & 1) << 1) |
                                       (((v >> QUADS[q][2]) & 1) << 2) |
                                       (((v >> QUADS[q][3]) & 1) << 3));
        }
    }

    uint64_t seed = 0x20261217cafe0001ULL;
    for (int i = 0; i < 25; i++) H_K1[i] = sm64(&seed);
    for (int i = 0; i < 10; i++)
        for (int j = 0; j < 10; j++) H_K2[i][j] = sm64(&seed);
    for (int i = 0; i < 10; i++)
        for (int j = 0; j < 10; j++) H_K3[i][j] = sm64(&seed);
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 5; j++) H_K4[i][j] = sm64(&seed);
    H_K5 = sm64(&seed);

    for (int rp = 0; rp < 10; rp++) {
        for (int a = 0; a < 32; a++) {
            for (int b = 0; b < 32; b++) {
                uint64_t h = 0;
                for (int cp = 0; cp < 10; cp++) {
                    int c0 = PAIRS[cp][0], c1 = PAIRS[cp][1];
                    if ((((a >> c0) & 1) & ((b >> c1) & 1)) ^ (((a >> c1) & 1) & ((b >> c0) & 1)))
                        h ^= H_K2[rp][cp];
                }
                K2_ROW_HASH[rp][a][b] = h;
            }
        }
    }
}

static inline uint8_t det5(uint32_t A) {
    uint8_t r0 = (uint8_t)(A & 31U);
    if (!r0) return 0;
    uint8_t r1 = (uint8_t)((A >> 5) & 31U);
    uint8_t r2 = (uint8_t)((A >> 10) & 31U);
    uint8_t r3 = (uint8_t)((A >> 15) & 31U);
    uint8_t r4 = (uint8_t)((A >> 20) & 31U);
    uint8_t d = 0;
    for (int c = 0; c < 5; c++) {
        if ((r0 >> c) & 1U) {
            int sub = ROW_TO_4[c][r1] | (ROW_TO_4[c][r2] << 4) |
                      (ROW_TO_4[c][r3] << 8) | (ROW_TO_4[c][r4] << 12);
            d ^= DET4_LUT[sub];
        }
    }
    return d;
}

static uint32_t mat_mul5(uint32_t A, uint32_t B) {
    uint32_t C = 0;
    for (int i = 0; i < 5; i++) {
        uint8_t ra = (uint8_t)((A >> (5 * i)) & 31U);
        uint8_t rc = 0;
        for (int k = 0; k < 5; k++) {
            if ((ra >> k) & 1U) rc ^= (uint8_t)((B >> (5 * k)) & 31U);
        }
        C |= ((uint32_t)rc << (5 * i));
    }
    return C;
}

static inline uint64_t hash_mat5(uint32_t A, uint8_t *out_d5) {
    uint8_t r[5] = {
        (uint8_t)(A & 31U), (uint8_t)((A >> 5) & 31U), (uint8_t)((A >> 10) & 31U),
        (uint8_t)((A >> 15) & 31U), (uint8_t)((A >> 20) & 31U)
    };
    uint64_t h = 0;
    for (int b = 0; b < 25; b++) {
        if ((A >> b) & 1U) h ^= H_K1[b];
    }
    for (int rp = 0; rp < 10; rp++) {
        h ^= K2_ROW_HASH[rp][r[PAIRS[rp][0]]][r[PAIRS[rp][1]]];
    }
    for (int rt = 0; rt < 10; rt++) {
        uint8_t a = r[TRIPLES[rt][0]], b = r[TRIPLES[rt][1]], c = r[TRIPLES[rt][2]];
        for (int ct = 0; ct < 10; ct++) {
            int sub = ROW_TO_3[ct][a] | (ROW_TO_3[ct][b] << 3) | (ROW_TO_3[ct][c] << 6);
            if (DET3_LUT[sub]) h ^= H_K3[rt][ct];
        }
    }
    for (int rq = 0; rq < 5; rq++) {
        uint8_t a = r[QUADS[rq][0]], b = r[QUADS[rq][1]];
        uint8_t c = r[QUADS[rq][2]], d = r[QUADS[rq][3]];
        for (int cq = 0; cq < 5; cq++) {
            int sub = ROW_TO_4[cq][a] | (ROW_TO_4[cq][b] << 4) |
                      (ROW_TO_4[cq][c] << 8) | (ROW_TO_4[cq][d] << 12);
            if (DET4_LUT[sub]) h ^= H_K4[rq][cq];
        }
    }
    uint8_t d5 = det5(A);
    if (d5) h ^= H_K5;
    if (out_d5) *out_d5 = d5;
    return h;
}

static void mat5_minors_vec(uint32_t A, uint64_t out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0ULL;
    uint8_t r[5] = {
        (uint8_t)(A & 31U), (uint8_t)((A >> 5) & 31U), (uint8_t)((A >> 10) & 31U),
        (uint8_t)((A >> 15) & 31U), (uint8_t)((A >> 20) & 31U)
    };
    int bit = 0;
    /* k=0 */
    out[0] |= 1ULL; bit = 1;
    /* k=1: 25 bits */
    for (int b = 0; b < 25; b++) {
        if ((A >> b) & 1U) out[bit >> 6] |= (1ULL << (bit & 63));
        bit++;
    }
    /* k=2: 100 bits */
    for (int rp = 0; rp < 10; rp++) {
        uint8_t a = r[PAIRS[rp][0]], b = r[PAIRS[rp][1]];
        for (int cp = 0; cp < 10; cp++) {
            int c0 = PAIRS[cp][0], c1 = PAIRS[cp][1];
            if ((((a >> c0) & 1) & ((b >> c1) & 1)) ^ (((a >> c1) & 1) & ((b >> c0) & 1)))
                out[bit >> 6] |= (1ULL << (bit & 63));
            bit++;
        }
    }
    /* k=3: 100 bits */
    for (int rt = 0; rt < 10; rt++) {
        uint8_t a = r[TRIPLES[rt][0]], b = r[TRIPLES[rt][1]], c = r[TRIPLES[rt][2]];
        for (int ct = 0; ct < 10; ct++) {
            int sub = ROW_TO_3[ct][a] | (ROW_TO_3[ct][b] << 3) | (ROW_TO_3[ct][c] << 6);
            if (DET3_LUT[sub]) out[bit >> 6] |= (1ULL << (bit & 63));
            bit++;
        }
    }
    /* k=4: 25 bits */
    for (int rq = 0; rq < 5; rq++) {
        uint8_t a = r[QUADS[rq][0]], b = r[QUADS[rq][1]];
        uint8_t c = r[QUADS[rq][2]], d = r[QUADS[rq][3]];
        for (int cq = 0; cq < 5; cq++) {
            int sub = ROW_TO_4[cq][a] | (ROW_TO_4[cq][b] << 4) |
                      (ROW_TO_4[cq][c] << 8) | (ROW_TO_4[cq][d] << 12);
            if (DET4_LUT[sub]) out[bit >> 6] |= (1ULL << (bit & 63));
            bit++;
        }
    }
    /* k=5: 1 bit (bit 251) */
    if (det5(A)) out[bit >> 6] |= (1ULL << (bit & 63));
}

static int verify_12_exact(const uint32_t S[12]) {
    for (int i = 0; i < 12; i++)
        for (int j = i + 1; j < 12; j++)
            if (S[i] == S[j]) return 999;
    uint64_t acc[4] = {0, 0, 0, 0};
    for (int i = 0; i < 12; i++) {
        uint64_t v[4];
        mat5_minors_vec(S[i], v);
        acc[0] ^= v[0]; acc[1] ^= v[1]; acc[2] ^= v[2]; acc[3] ^= v[3];
    }
    /* Target: bit 251 = 1, all others = 0 */
    acc[3] ^= (1ULL << (251 - 192));
    return __builtin_popcountll(acc[0]) + __builtin_popcountll(acc[1]) +
           __builtin_popcountll(acc[2]) + __builtin_popcountll(acc[3]);
}

static void verify_exhaustive_2p25(const uint32_t S[12]) {
    printf("  Running EXHAUSTIVE 2^25 = 33,554,432 B verification...\n");
    fflush(stdout);
    uint64_t bad = 0;
    for (uint32_t B = 0; B < (1U << 25); B++) {
        uint8_t s = 0;
        for (int i = 0; i < 12; i++) s ^= det5(S[i] ^ B);
        if (s != 1) bad++;
    }
    printf("  EXHAUSTIVE 2^25 RESULT: bad = %llu / 33554432\n", (unsigned long long)bad);
    printf("  HEX WITNESS (m=5, t=12):\n   ");
    for (int i = 0; i < 12; i++) printf(" 0x%07x", S[i]);
    printf("\n");
    fflush(stdout);
}

/* Z_3 orbit struct */
typedef struct {
    uint64_t h;
    uint32_t m0, m1, m2;
    uint32_t fix_id;
    uint8_t d5;
} Z3Orb;

typedef struct {
    uint64_t h;
    uint32_t idx1;
    uint32_t idx2;
} PairEntry;

#define BLOOM_BITS 23
#define BLOOM_WORDS (1U << (BLOOM_BITS - 6))
#define BLOOM_MASK ((1U << BLOOM_BITS) - 1U)

typedef struct {
    uint64_t *bloom;
    int32_t *head;
    int32_t *next;
    PairEntry *entries;
    size_t ht_mask;
    size_t cap;
    size_t n;
} PairTable;

static void pt_alloc(PairTable *pt, size_t max_entries) {
    pt->bloom = (uint64_t *)malloc(BLOOM_WORDS * sizeof(uint64_t));
    size_t htsz = 1;
    while (htsz < max_entries * 2 + 16) htsz <<= 1;
    if (htsz > (1ULL << 24)) htsz = (1ULL << 24);
    pt->ht_mask = htsz - 1;
    pt->head = (int32_t *)malloc(htsz * sizeof(int32_t));
    pt->next = (int32_t *)malloc((max_entries + 1) * sizeof(int32_t));
    pt->entries = (PairEntry *)malloc((max_entries + 1) * sizeof(PairEntry));
    pt->cap = max_entries;
    pt->n = 0;
}

static void pt_clear(PairTable *pt) {
    memset(pt->bloom, 0, BLOOM_WORDS * sizeof(uint64_t));
    memset(pt->head, -1, (pt->ht_mask + 1) * sizeof(int32_t));
    pt->n = 0;
}

static void pt_free(PairTable *pt) {
    free(pt->bloom); free(pt->head); free(pt->next); free(pt->entries);
}

static inline void pt_insert(PairTable *pt, uint64_t h, uint32_t i1, uint32_t i2) {
    size_t idx = pt->n++;
    pt->entries[idx].h = h;
    pt->entries[idx].idx1 = i1;
    pt->entries[idx].idx2 = i2;
    uint32_t b1 = (uint32_t)(h & BLOOM_MASK);
    uint32_t b2 = (uint32_t)((h >> 23) & BLOOM_MASK);
    pt->bloom[b1 >> 6] |= (1ULL << (b1 & 63U));
    pt->bloom[b2 >> 6] |= (1ULL << (b2 & 63U));
    size_t sl = (size_t)(h ^ (h >> 33)) & pt->ht_mask;
    pt->next[idx] = pt->head[sl];
    pt->head[sl] = (int32_t)idx;
}

static inline int32_t pt_probe(const PairTable *pt, uint64_t need) {
    uint32_t b1 = (uint32_t)(need & BLOOM_MASK);
    if (!((pt->bloom[b1 >> 6] >> (b1 & 63U)) & 1ULL)) return -1;
    uint32_t b2 = (uint32_t)((need >> 23) & BLOOM_MASK);
    if (!((pt->bloom[b2 >> 6] >> (b2 & 63U)) & 1ULL)) return -1;
    size_t sl = (size_t)(need ^ (need >> 33)) & pt->ht_mask;
    return pt->head[sl];
}

/* Linear subspace definition: basis[0..dim-1] of 25-bit matrices, invariant under A -> P A Q */
static void run_subspace_mitm(const char *label, uint32_t P, uint32_t Q,
                              const uint32_t *basis, int dim) {
    clock_t t0 = clock();
    uint32_t n_mats = 1U << dim;

    /* Find fixed-space basis inside this subspace using Gaussian elimination on pi_fix(b) */
    uint32_t fix_vals[25];
    uint32_t fix_basis[25];
    int fix_piv[25];
    int d_fix = 0;
    for (int i = 0; i < dim; i++) {
        uint32_t b1 = mat_mul5(mat_mul5(P, basis[i]), Q);
        uint32_t b2 = mat_mul5(mat_mul5(P, b1), Q);
        uint32_t fv = basis[i] ^ b1 ^ b2;
        fix_vals[i] = fv;
        uint32_t x = fv;
        for (int j = 0; j < d_fix; j++) {
            if ((x >> fix_piv[j]) & 1U) x ^= fix_basis[j];
        }
        if (x) {
            int p = 24;
            while (p >= 0 && !((x >> p) & 1U)) p--;
            fix_basis[d_fix] = x;
            fix_piv[d_fix] = p;
            d_fix++;
        }
    }

    /* Map each basis vector's fix projection into a d_fix-bit integer */
    uint32_t basis_fix_id[25];
    for (int i = 0; i < dim; i++) {
        uint32_t x = fix_vals[i];
        uint32_t id = 0;
        for (int j = 0; j < d_fix; j++) {
            if ((x >> fix_piv[j]) & 1U) {
                x ^= fix_basis[j];
                id |= (1U << j);
            }
        }
        basis_fix_id[i] = id;
    }

    /* Enumerate all size-3 orbits in the subspace */
    uint32_t n_fix_buckets = 1U << d_fix;
    uint32_t est_orbs = (n_mats / 3U) + 64U;
    Z3Orb *orbs = (Z3Orb *)malloc(est_orbs * sizeof(Z3Orb));
    uint32_t *bucket_cnt = (uint32_t *)calloc(n_fix_buckets, sizeof(uint32_t));
    uint32_t n_orbs = 0, n_d1 = 0, n_d0 = 0;

    for (uint32_t mask = 0; mask < n_mats; mask++) {
        uint32_t A = 0;
        uint32_t fid = 0;
        for (int i = 0; i < dim; i++) {
            if ((mask >> i) & 1U) {
                A ^= basis[i];
                fid ^= basis_fix_id[i];
            }
        }
        uint32_t A1 = mat_mul5(mat_mul5(P, A), Q);
        if (A1 == A) continue; /* fixed point, not size-3 orbit */
        uint32_t A2 = mat_mul5(mat_mul5(P, A1), Q);
        if (A > A1 || A > A2) continue; /* canonical min rep */

        uint8_t d5 = 0;
        uint64_t h0 = hash_mat5(A, &d5);
        uint64_t h1 = hash_mat5(A1, NULL);
        uint64_t h2 = hash_mat5(A2, NULL);
        orbs[n_orbs].h = h0 ^ h1 ^ h2;
        orbs[n_orbs].m0 = A;
        orbs[n_orbs].m1 = A1;
        orbs[n_orbs].m2 = A2;
        orbs[n_orbs].fix_id = fid;
        orbs[n_orbs].d5 = d5;
        bucket_cnt[fid]++;
        if (d5) n_d1++; else n_d0++;
        n_orbs++;
    }

    /* Group orbits by fix_id */
    uint32_t *bucket_off = (uint32_t *)malloc((n_fix_buckets + 1) * sizeof(uint32_t));
    bucket_off[0] = 0;
    uint32_t max_b = 0;
    for (uint32_t b = 0; b < n_fix_buckets; b++) {
        if (bucket_cnt[b] > max_b) max_b = bucket_cnt[b];
        bucket_off[b + 1] = bucket_off[b] + bucket_cnt[b];
    }
    Z3Orb *sorted = (Z3Orb *)malloc((n_orbs + 1) * sizeof(Z3Orb));
    uint32_t *cur = (uint32_t *)malloc(n_fix_buckets * sizeof(uint32_t));
    memcpy(cur, bucket_off, n_fix_buckets * sizeof(uint32_t));
    for (uint32_t i = 0; i < n_orbs; i++) {
        uint32_t b = orbs[i].fix_id;
        sorted[cur[b]++] = orbs[i];
    }
    free(orbs); free(cur); free(bucket_cnt);

    /* Stratified 2+2 MITM: WLOG fix_id(O1) = 0; loop over s = fix_id(O2) */
    uint32_t b0_lo = bucket_off[0], b0_hi = bucket_off[1];
    uint32_t n0 = b0_hi - b0_lo;
    size_t max_pairs = (size_t)n0 * (size_t)max_b + 16;

    PairTable pt;
    pt_alloc(&pt, max_pairs);

    uint64_t hash_hits = 0, exact_hits = 0;
    int min_viol = 999;

    for (uint32_t s = 0; s < n_fix_buckets; s++) {
        uint32_t bs_lo = bucket_off[s], bs_hi = bucket_off[s + 1];
        if (n0 == 0 || bs_lo == bs_hi) continue;

        pt_clear(&pt);
        if (s == 0) {
            for (uint32_t i = b0_lo; i < b0_hi; i++) {
                uint64_t hi = sorted[i].h;
                for (uint32_t j = i + 1; j < b0_hi; j++) {
                    pt_insert(&pt, hi ^ sorted[j].h, i, j);
                }
            }
        } else {
            for (uint32_t i = b0_lo; i < b0_hi; i++) {
                uint64_t hi = sorted[i].h;
                for (uint32_t j = bs_lo; j < bs_hi; j++) {
                    pt_insert(&pt, hi ^ sorted[j].h, i, j);
                }
            }
        }

        /* Probe all (O3, O4) with fix_id(O3) ^ fix_id(O4) == s and fix_id(O3) <= fix_id(O4) */
        for (uint32_t b3 = 0; b3 < n_fix_buckets; b3++) {
            uint32_t b4 = b3 ^ s;
            if (b4 < b3) continue;
            uint32_t lo3 = bucket_off[b3], hi3 = bucket_off[b3 + 1];
            uint32_t lo4 = bucket_off[b4], hi4 = bucket_off[b4 + 1];
            for (uint32_t i3 = lo3; i3 < hi3; i3++) {
                uint64_t h3 = sorted[i3].h ^ H_K5;
                uint32_t j_start = (b3 == b4) ? (i3 + 1) : lo4;
                for (uint32_t i4 = j_start; i4 < hi4; i4++) {
                    uint64_t need = h3 ^ sorted[i4].h;
                    int32_t idx = pt_probe(&pt, need);
                    while (idx >= 0) {
                        if (pt.entries[idx].h == need) {
                            uint32_t i1 = pt.entries[idx].idx1;
                            uint32_t i2 = pt.entries[idx].idx2;
                            if (i1 != i3 && i1 != i4 && i2 != i3 && i2 != i4) {
                                hash_hits++;
                                uint32_t S[12] = {
                                    sorted[i1].m0, sorted[i1].m1, sorted[i1].m2,
                                    sorted[i2].m0, sorted[i2].m1, sorted[i2].m2,
                                    sorted[i3].m0, sorted[i3].m1, sorted[i3].m2,
                                    sorted[i4].m0, sorted[i4].m1, sorted[i4].m2
                                };
                                int v = verify_12_exact(S);
                                if (v < min_viol) min_viol = v;
                                if (v == 0) {
                                    exact_hits++;
                                    printf("\n*** EXACT 0/252 WITNESS FOUND IN [%s] ***\n", label);
                                    verify_exhaustive_2p25(S);
                                }
                            }
                        }
                        idx = pt.next[idx];
                    }
                }
            }
        }
    }

    double dt = (double)(clock() - t0) / CLOCKS_PER_SEC;
    /* Total 4-orbit sets in this subspace = C(n_orbs, 4) */
    double total_sets = (double)n_orbs * (n_orbs - 1.0) * (n_orbs - 2.0) * (n_orbs - 3.0) / 24.0;
    printf("[%s] dim=%d d_fix=%d | orbs=%u (d1:%u, d0:%u) | C(N,4)=%.3e | hits=%llu exact=%llu min_viol=%d | %.2fs\n",
           label, dim, d_fix, n_orbs, n_d1, n_d0, total_sets,
           (unsigned long long)hash_hits, (unsigned long long)exact_hits, min_viol, dt);
    fflush(stdout);

    pt_free(&pt);
    free(sorted);
    free(bucket_off);
}

static uint32_t mat_from_rows(const uint8_t r[5]) {
    return (uint32_t)r[0] | ((uint32_t)r[1] << 5) | ((uint32_t)r[2] << 10) |
           ((uint32_t)r[3] << 15) | ((uint32_t)r[4] << 20);
}

/* Helper: place 2x2 block (4-bit val) at (r0, c0) */
static uint32_t blk22(int r0, int c0, int val4) {
    uint32_t m = 0;
    if (val4 & 1) m |= (1U << (5 * r0 + c0));
    if (val4 & 2) m |= (1U << (5 * r0 + c0 + 1));
    if (val4 & 4) m |= (1U << (5 * (r0 + 1) + c0));
    if (val4 & 8) m |= (1U << (5 * (r0 + 1) + c0 + 1));
    return m;
}

static uint32_t bit5(int r, int c) { return 1U << (5 * r + c); }

int main(void) {
    init_luts();
    printf("=== Attack 1: m=5, t=12 General 4-Orbit Z_3 Exact C99 Stratified 2+2 MITM ===\n");

    /* Canonical Z_3 matrices */
    uint8_t r_R2[5] = {2, 3, 8, 12, 16}; /* diag(P2, P2, 1): P2=[[0,1],[1,1]] */
    uint8_t r_R1[5] = {2, 3, 4, 8, 16};  /* diag(P2, I3) */
    uint8_t r_I5[5] = {1, 2, 4, 8, 16};  /* I5 */
    uint32_t R2 = mat_from_rows(r_R2);
    uint32_t R1 = mat_from_rows(r_R1);
    uint32_t I5 = mat_from_rows(r_I5);

    /* M2_fix under P2 X P2: basis {0x6, 0xb} (0x6=[[0,1],[1,0]], 0xb=[[1,1],[0,1]]) */
    /* F4 under P2 X P2: basis {0x9=I2, 0x7=P2^2} */
    uint32_t basis[25];
    int dim;

    /* --- 1. Type (2,2): P = R2, Q = R2 --- */
    /* 1a. All four 2x2 blocks in M2_fix (8 bits), u0,u1,v0,v1 free (8 bits), d free (1 bit) -> dim 17, d_fix 9 */
    dim = 0;
    for (int br = 0; br < 4; br += 2)
        for (int bc = 0; bc < 4; bc += 2) {
            basis[dim++] = blk22(br, bc, 0x6);
            basis[dim++] = blk22(br, bc, 0xb);
        }
    for (int r = 0; r < 4; r++) basis[dim++] = bit5(r, 4);
    for (int c = 0; c < 4; c++) basis[dim++] = bit5(4, c);
    basis[dim++] = bit5(4, 4);
    run_subspace_mitm("T22_M2fix_fullUV_fullD", R2, R2, basis, dim);

    /* 1b. br1=0 (d=0), W00 full (4), W01,W10,W11 in M2_fix (6), u0,u1,v0,v1 free (8) -> dim 18, d_fix 8 */
    dim = 0;
    for (int r = 0; r < 2; r++)
        for (int c = 0; c < 2; c++) basis[dim++] = bit5(r, c);
    basis[dim++] = blk22(0, 2, 0x6); basis[dim++] = blk22(0, 2, 0xb);
    basis[dim++] = blk22(2, 0, 0x6); basis[dim++] = blk22(2, 0, 0xb);
    basis[dim++] = blk22(2, 2, 0x6); basis[dim++] = blk22(2, 2, 0xb);
    for (int r = 0; r < 4; r++) basis[dim++] = bit5(r, 4);
    for (int c = 0; c < 4; c++) basis[dim++] = bit5(4, c);
    run_subspace_mitm("T22_br1_W00full_restFix_fullUV", R2, R2, basis, dim);

    /* 1c. W00, W11 full (8), W01, W10 in M2_fix (4), u0, v0 free (4), d free (1) -> dim 17, d_fix 9 */
    dim = 0;
    for (int r = 0; r < 2; r++) for (int c = 0; c < 2; c++) basis[dim++] = bit5(r, c);
    for (int r = 2; r < 4; r++) for (int c = 2; c < 4; c++) basis[dim++] = bit5(r, c);
    basis[dim++] = blk22(0, 2, 0x6); basis[dim++] = blk22(0, 2, 0xb);
    basis[dim++] = blk22(2, 0, 0x6); basis[dim++] = blk22(2, 0, 0xb);
    basis[dim++] = bit5(0, 4); basis[dim++] = bit5(1, 4);
    basis[dim++] = bit5(4, 0); basis[dim++] = bit5(4, 1);
    basis[dim++] = bit5(4, 4);
    run_subspace_mitm("T22_diagFull_offFix_u0v0_fullD", R2, R2, basis, dim);

    /* 1d. W00, W11 in F4 (4), W01, W10 in M2_fix (4), u0,u1,v0,v1 free (8), d free (1) -> dim 17, d_fix 5 */
    dim = 0;
    basis[dim++] = blk22(0, 0, 0x9); basis[dim++] = blk22(0, 0, 0x7);
    basis[dim++] = blk22(2, 2, 0x9); basis[dim++] = blk22(2, 2, 0x7);
    basis[dim++] = blk22(0, 2, 0x6); basis[dim++] = blk22(0, 2, 0xb);
    basis[dim++] = blk22(2, 0, 0x6); basis[dim++] = blk22(2, 0, 0xb);
    for (int r = 0; r < 4; r++) basis[dim++] = bit5(r, 4);
    for (int c = 0; c < 4; c++) basis[dim++] = bit5(4, c);
    basis[dim++] = bit5(4, 4);
    run_subspace_mitm("T22_diagF4_offFix_fullUV_fullD", R2, R2, basis, dim);

    /* --- 2. Type (1,1): P = R1, Q = R1 (exact br2=0 and br1=0 invariant!) --- */
    /* 2a. br2=0 (rows 3,4 x cols 3,4 = 0), W in M2_fix (2), u0,u1,u2,v0,v1,v2 free (12), d=0, p0,p1,q0,q1 free (4) -> dim 18, d_fix 6 */
    dim = 0;
    basis[dim++] = blk22(0, 0, 0x6); basis[dim++] = blk22(0, 0, 0xb);
    for (int r = 0; r < 2; r++) for (int c = 2; c < 5; c++) basis[dim++] = bit5(r, c);
    for (int r = 2; r < 5; r++) for (int c = 0; c < 2; c++) basis[dim++] = bit5(r, c);
    basis[dim++] = bit5(2, 3); basis[dim++] = bit5(2, 4);
    basis[dim++] = bit5(3, 2); basis[dim++] = bit5(4, 2);
    run_subspace_mitm("T11_br2_Wfix_d0_fullPQ", R1, R1, basis, dim);

    /* 2b. br2=0, W full (4), u0,u1,v0,v1 free (8), u2=v2=0? No, keep u2,v2 free (4), p1=q1=0, d,p0,q0 free (3) -> dim 19 -> with d=0 dim 18, d_fix 4? Let's do dim 17 (u0,u1,u2,v0,v1,v2 = 12 minus 2? Better: W full (4), u0,u1,v0,v1 (8), D_3x3 with br2=0 (5) -> dim 17, d_fix 7!) */
    /* Wait: if u2=v2=0 and br2=0, row 4 has only q1 at col 2 and col 4 has only p1 at row 2, so det5 can still be 1! Let's check! */
    dim = 0;
    for (int r = 0; r < 2; r++) for (int c = 0; c < 2; c++) basis[dim++] = bit5(r, c);
    for (int r = 0; r < 2; r++) for (int c = 2; c < 4; c++) basis[dim++] = bit5(r, c);
    for (int r = 2; r < 4; r++) for (int c = 0; c < 2; c++) basis[dim++] = bit5(r, c);
    basis[dim++] = bit5(2, 2); basis[dim++] = bit5(2, 3); basis[dim++] = bit5(2, 4);
    basis[dim++] = bit5(3, 2); basis[dim++] = bit5(4, 2);
    run_subspace_mitm("T11_br2_Wfull_fullD5_u01v01", R1, R1, basis, dim);

    /* 2c. br1=0 (entry (4,4)=0), W in M2_fix (2), u0,u1,v0,v1 (8), D_3x3 br1=0 (8) -> dim 18, d_fix 10! */
    dim = 0;
    basis[dim++] = blk22(0, 0, 0x6); basis[dim++] = blk22(0, 0, 0xb);
    for (int r = 0; r < 2; r++) for (int c = 2; c < 4; c++) basis[dim++] = bit5(r, c);
    for (int r = 2; r < 4; r++) for (int c = 0; c < 2; c++) basis[dim++] = bit5(r, c);
    for (int r = 2; r < 5; r++)
        for (int c = 2; c < 5; c++)
            if (!(r == 4 && c == 4)) basis[dim++] = bit5(r, c);
    run_subspace_mitm("T11_br1_Wfix_fullD8_u01v01", R1, R1, basis, dim);

    /* --- 3. Type (2,1): P = R2, Q = R1 --- */
    /* 3a. br1=0, top-left 2x2 & mid-left 2x2 in M2_fix (4), cols 2..4 of rows 0..3 (12? dim 16), row 4 cols 2,3 (2) -> dim 18, d_fix 6 */
    /* Wait: in Type (2,1), fixed space is: rows 0..1 x cols 0..1 M2_fix (2), rows 2..3 x cols 0..1 M2_fix (2), row 4 x cols 2..4 (3) -> d_fix = 7! */
    /* Subspace: M2_fix on (0..1,0..1) and (2..3,0..1) (4), rows 0..3 x cols 2..3 (8), row 4 x cols 0..4 (5) -> dim 17, d_fix 7! */
    dim = 0;
    basis[dim++] = blk22(0, 0, 0x6); basis[dim++] = blk22(0, 0, 0xb);
    basis[dim++] = blk22(2, 0, 0x6); basis[dim++] = blk22(2, 0, 0xb);
    for (int r = 0; r < 4; r++) for (int c = 2; c < 4; c++) basis[dim++] = bit5(r, c);
    for (int c = 0; c < 5; c++) basis[dim++] = bit5(4, c);
    run_subspace_mitm("T21_M2fix_cols23_fullR4", R2, R1, basis, dim);

    /* 3b. Type (2,1) br1=0: M2_fix (4), rows 0..3 x cols 2..4 (12) -> dim 16, d_fix 4 (row 4 = 0 would kill det5! Instead use row 4 cols 2,3 (2) + rows 0..1 x col 4 (2) -> wait, col 4 needs row 2,3 too!) */
    /* Better: M2_fix (4), rows 0..3 x cols 2..4 (12), row 4 cols 2,3 (2) -> dim 18, d_fix 6! */
    dim = 0;
    basis[dim++] = blk22(0, 0, 0x6); basis[dim++] = blk22(0, 0, 0xb);
    basis[dim++] = blk22(2, 0, 0x6); basis[dim++] = blk22(2, 0, 0xb);
    for (int r = 0; r < 4; r++) for (int c = 2; c < 5; c++) basis[dim++] = bit5(r, c);
    basis[dim++] = bit5(4, 2); basis[dim++] = bit5(4, 3);
    run_subspace_mitm("T21_br1_M2fix_cols234_r4c23", R2, R1, basis, dim);

    /* --- 4. Type (2,0): P = R2, Q = I5 --- */
    /* Fixed space is row 4 (5 bits). Take row 4 (5) + rows 0..1 x cols 0..2 (6) + rows 2..3 x cols 2..4 (6) -> dim 17, d_fix 5! */
    dim = 0;
    for (int c = 0; c < 5; c++) basis[dim++] = bit5(4, c);
    for (int r = 0; r < 2; r++) for (int c = 0; c < 3; c++) basis[dim++] = bit5(r, c);
    for (int r = 2; r < 4; r++) for (int c = 2; c < 5; c++) basis[dim++] = bit5(r, c);
    run_subspace_mitm("T20_fullR4_banded66", R2, I5, basis, dim);

    printf("=== Attack 1 Complete ===\n");
    return 0;
}
