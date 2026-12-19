#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

/*
 * Exact Exhaustive Meet-in-the-Middle (MITM) Symmetry Solver for m = 5!
 * Searches:
 *   - Z_7 actions (P_7^k A Q_7^k, k=0..6) for t = 14 (2 orbits of size 7)
 *   - Z_5 actions (P_5^k A Q_5^k, k=0..4) for t = 10 (2 orbits of size 5)
 *     and t = 12 (2 orbits of size 5 + 2 fixed matrices)
 *   - Z_5(4+1) actions for t = 10 and t = 12
 *
 * Uses exact 252-minor hashing (four uint64_t words: 256 bits) in an open-addressed hash table.
 */

static uint8_t det3_lut[512];
static uint8_t det4_lut[65536];
static const int PAIRS[10][2] = {
    {0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}
};
static const int TRIPLES[10][3] = {
    {0,1,2},{0,1,3},{0,1,4},{0,2,3},{0,2,4},{0,3,4},{1,2,3},{1,2,4},{1,3,4},{2,3,4}
};
static const int QUADS[5][4] = {
    {1,2,3,4},{0,2,3,4},{0,1,3,4},{0,1,2,4},{0,1,2,3}
};
static uint8_t row_to_2[10][32];
static uint8_t row_to_3[10][32];
static uint8_t row_to_4[5][32];

static int rank_small(uint8_t rows[5], int m) {
    uint8_t a[5];
    for (int i = 0; i < m; i++) a[i] = rows[i];
    int r = 0;
    for (int c = 0; c < m; c++) {
        int piv = -1;
        for (int i = r; i < m; i++) if ((a[i] >> c) & 1) { piv = i; break; }
        if (piv < 0) continue;
        uint8_t tmp = a[r]; a[r] = a[piv]; a[piv] = tmp;
        for (int i = 0; i < m; i++) if (i != r && ((a[i] >> c) & 1)) a[i] ^= a[r];
        r++;
    }
    return r;
}

static void init_luts(void) {
    for (int x = 0; x < 512; x++) {
        uint8_t rows[5] = {(uint8_t)(x & 7), (uint8_t)((x >> 3) & 7), (uint8_t)((x >> 6) & 7), 0, 0};
        det3_lut[x] = (uint8_t)(rank_small(rows, 3) == 3 ? 1 : 0);
    }
    for (int x = 0; x < 65536; x++) {
        uint8_t rows[5] = {
            (uint8_t)(x & 15), (uint8_t)((x >> 4) & 15),
            (uint8_t)((x >> 8) & 15), (uint8_t)((x >> 12) & 15), 0
        };
        det4_lut[x] = (uint8_t)(rank_small(rows, 4) == 4 ? 1 : 0);
    }
    for (int p = 0; p < 10; p++) {
        for (int v = 0; v < 32; v++) {
            row_to_2[p][v] = (uint8_t)(((v >> PAIRS[p][0]) & 1) | (((v >> PAIRS[p][1]) & 1) << 1));
            row_to_3[p][v] = (uint8_t)(((v >> TRIPLES[p][0]) & 1) |
                                       (((v >> TRIPLES[p][1]) & 1) << 1) |
                                       (((v >> TRIPLES[p][2]) & 1) << 2));
        }
    }
    for (int q = 0; q < 5; q++) {
        for (int v = 0; v < 32; v++) {
            row_to_4[q][v] = (uint8_t)(((v >> QUADS[q][0]) & 1) |
                                       (((v >> QUADS[q][1]) & 1) << 1) |
                                       (((v >> QUADS[q][2]) & 1) << 2) |
                                       (((v >> QUADS[q][3]) & 1) << 3));
        }
    }
}

static inline uint8_t det5(uint32_t A) {
    uint8_t r0 = (uint8_t)(A & 31);
    if (r0 == 0) return 0;
    uint8_t r1 = (uint8_t)((A >> 5) & 31);
    uint8_t r2 = (uint8_t)((A >> 10) & 31);
    uint8_t r3 = (uint8_t)((A >> 15) & 31);
    uint8_t r4 = (uint8_t)((A >> 20) & 31);
    uint8_t d = 0;
    for (int c = 0; c < 5; c++) {
        if ((r0 >> c) & 1) {
            int sub = row_to_4[c][r1] | (row_to_4[c][r2] << 4) |
                      (row_to_4[c][r3] << 8) | (row_to_4[c][r4] << 12);
            d ^= det4_lut[sub];
        }
    }
    return d;
}

typedef struct {
    uint64_t w[4]; /* w[0]: k1(25)+k2_lo(39), w[1]: k2_hi(61)+k3(3), ... wait keep clean! */
} Vec252;

/* Clean layout:
 * w[0]: k1 (bits 0..24), k2 bits 0..38 (bits 25..63) -- actually simpler:
 * w[0]: k2_lo (64 bits)
 * w[1]: k2_hi (36 bits) | (k1 << 36? 36+25=61 <= 64!) YES!
 * w[2]: k3_lo (64 bits)
 * w[3]: k3_hi (36 bits) | (k4 << 36: 25 bits -> bits 36..60) | (k5 << 61)
 * Target for S: w[0]=0, w[1]=0, w[2]=0, w[3]=(1ULL<<61).
 */
static inline Vec252 minors252(uint32_t A) {
    uint8_t r[5] = {
        (uint8_t)(A & 31), (uint8_t)((A >> 5) & 31), (uint8_t)((A >> 10) & 31),
        (uint8_t)((A >> 15) & 31), (uint8_t)((A >> 20) & 31)
    };
    Vec252 v = {{0, (uint64_t)A << 36, 0, 0}};
    int idx = 0;
    for (int rp = 0; rp < 10; rp++) {
        uint8_t a = r[PAIRS[rp][0]], b = r[PAIRS[rp][1]];
        for (int cp = 0; cp < 10; cp++) {
            uint8_t x = row_to_2[cp][a], y = row_to_2[cp][b];
            uint64_t det = (uint64_t)(((x & 1) & (y >> 1)) ^ ((x >> 1) & (y & 1)));
            if (idx < 64) v.w[0] |= (det << idx);
            else v.w[1] |= (det << (idx - 64));
            idx++;
        }
    }
    idx = 0;
    for (int rt = 0; rt < 10; rt++) {
        uint8_t r0 = r[TRIPLES[rt][0]], r1 = r[TRIPLES[rt][1]], r2 = r[TRIPLES[rt][2]];
        for (int ct = 0; ct < 10; ct++) {
            int sub = row_to_3[ct][r0] | (row_to_3[ct][r1] << 3) | (row_to_3[ct][r2] << 6);
            uint64_t d = det3_lut[sub];
            if (idx < 64) v.w[2] |= (d << idx);
            else v.w[3] |= (d << (idx - 64));
            idx++;
        }
    }
    int bit4 = 36;
    for (int rq = 0; rq < 5; rq++) {
        uint8_t r0 = r[QUADS[rq][0]], r1 = r[QUADS[rq][1]], r2 = r[QUADS[rq][2]], r3 = r[QUADS[rq][3]];
        for (int cq = 0; cq < 5; cq++) {
            int sub = row_to_4[cq][r0] | (row_to_4[cq][r1] << 4) |
                      (row_to_4[cq][r2] << 8) | (row_to_4[cq][r3] << 12);
            v.w[3] |= ((uint64_t)det4_lut[sub] << bit4);
            bit4++;
        }
    }
    v.w[3] |= ((uint64_t)det5(A) << 61);
    return v;
}

static inline Vec252 v_xor(Vec252 a, Vec252 b) {
    Vec252 c;
    c.w[0] = a.w[0] ^ b.w[0];
    c.w[1] = a.w[1] ^ b.w[1];
    c.w[2] = a.w[2] ^ b.w[2];
    c.w[3] = a.w[3] ^ b.w[3];
    return c;
}

static inline uint64_t hash_v(Vec252 v) {
    uint64_t h = v.w[0] * 0x9e3779b97f4a7c15ULL;
    h ^= (v.w[1] + 0xbf58476d1ce4e5b9ULL) * 0x94d049bb133111ebULL;
    h ^= (v.w[2] * 0x517cc1b727220a95ULL);
    h ^= (v.w[3] * 0x2545f4914f6cdd1dULL);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

/* 5x5 matrix multiplication */
static uint32_t mat_mul5(uint32_t A, uint32_t B) {
    uint32_t C = 0;
    for (int i = 0; i < 5; i++) {
        uint8_t ra = (uint8_t)((A >> (5 * i)) & 31);
        uint8_t rc = 0;
        for (int k = 0; k < 5; k++) {
            if ((ra >> k) & 1) rc ^= (uint8_t)((B >> (5 * k)) & 31);
        }
        C |= ((uint32_t)rc << (5 * i));
    }
    return C;
}

static uint32_t mat_pow5(uint32_t A, int e) {
    uint32_t R = (1u<<0)|(1u<<6)|(1u<<12)|(1u<<18)|(1u<<24); /* I_5 */
    uint32_t B = A;
    while (e > 0) {
        if (e & 1) R = mat_mul5(R, B);
        B = mat_mul5(B, B);
        e >>= 1;
    }
    return R;
}

/* Compute basis of fixed subspace {M : P M Q = M} and a complementary subspace! */
static void decompose_fixed_and_comp(uint32_t P, uint32_t Q,
                                     uint32_t fix_basis[25], int *fix_dim,
                                     uint32_t comp_basis[25], int *comp_dim) {
    /* Linear map T(M) = P M Q ^ M on F_2^25. Build 25 rows of (T(e_b), e_b) or find kernel of T. */
    uint32_t cols[25];
    for (int b = 0; b < 25; b++) {
        uint32_t e = 1u << b;
        cols[b] = mat_mul5(mat_mul5(P, e), Q) ^ e;
    }
    /* Row-reduce 25x25 matrix where row r has bit c = (cols[c] >> r) & 1 */
    uint32_t rows[25];
    for (int r = 0; r < 25; r++) {
        uint32_t rw = 0;
        for (int c = 0; c < 25; c++) if ((cols[c] >> r) & 1) rw |= (1u << c);
        rows[r] = rw;
    }
    int piv_col[25];
    int is_piv[25] = {0};
    int rk = 0;
    for (int c = 0; c < 25 && rk < 25; c++) {
        int piv = -1;
        for (int r = rk; r < 25; r++) if ((rows[r] >> c) & 1) { piv = r; break; }
        if (piv < 0) continue;
        uint32_t tmp = rows[rk]; rows[rk] = rows[piv]; rows[piv] = tmp;
        for (int r = 0; r < 25; r++) if (r != rk && ((rows[r] >> c) & 1)) rows[r] ^= rows[rk];
        piv_col[rk] = c;
        is_piv[c] = 1;
        rk++;
    }
    int fd = 0, cd = 0;
    for (int c = 0; c < 25; c++) {
        if (!is_piv[c]) {
            uint32_t v = 1u << c;
            for (int r = 0; r < rk; r++) if ((rows[r] >> c) & 1) v |= (1u << piv_col[r]);
            fix_basis[fd++] = v;
        } else {
            comp_basis[cd++] = 1u << c;
        }
    }
    *fix_dim = fd;
    *comp_dim = cd;
}

typedef struct {
    Vec252 key;
    uint32_t mat;
    uint8_t used;
} HEntry;

static int verify_exhaustive_m5(const uint32_t *S, int t) {
    uint32_t bad = 0;
    for (uint32_t B = 0; B < (1u << 25); B++) {
        uint8_t s = 0;
        for (int i = 0; i < t; i++) s ^= det5(S[i] ^ B);
        if (s != 1) bad++;
    }
    return (int)bad;
}

static int run_mitm_action(const char *name, uint32_t P, uint32_t Q, int order, int try_plus2) {
    uint32_t Ps[8], Qs[8];
    for (int k = 0; k < order; k++) {
        Ps[k] = mat_pow5(P, k);
        Qs[k] = mat_pow5(Q, k);
    }
    uint32_t fix_b[25], comp_b[25];
    int fd = 0, cd = 0;
    decompose_fixed_and_comp(P, Q, fix_b, &fd, comp_b, &cd);
    if (cd > 21) {
        printf("[%s] comp_dim=%d too large for RAM MITM, skipping\n", name, cd);
        return 0;
    }

    uint32_t N = 1u << cd;
    uint32_t cap = N * 2;
    HEntry *ht = (HEntry *)calloc(cap, sizeof(HEntry));
    if (!ht) { fprintf(stderr, "OOM\n"); return 0; }
    uint32_t mask = cap - 1;

    clock_t t0 = clock();
    /* Precompute orbit minors for all A in comp_span (size 2^cd) and insert into HT */
    Vec252 *vals = (Vec252 *)malloc((size_t)N * sizeof(Vec252));
    uint32_t *mats = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));

    /* Gray-code or simple loop to generate comp_span */
    for (uint32_t idx = 0; idx < N; idx++) {
        uint32_t A = 0;
        uint32_t x = idx;
        while (x) {
            int b = __builtin_ctz(x);
            A ^= comp_b[b];
            x &= x - 1;
        }
        mats[idx] = A;
        Vec252 orb = {{0, 0, 0, 0}};
        for (int k = 0; k < order; k++) {
            uint32_t Ak = mat_mul5(mat_mul5(Ps[k], A), Qs[k]);
            orb = v_xor(orb, minors252(Ak));
        }
        vals[idx] = orb;
        uint32_t h = (uint32_t)(hash_v(orb) & mask);
        while (ht[h].used) h = (h + 1) & mask;
        ht[h].key = orb;
        ht[h].mat = A;
        ht[h].used = 1;
    }

    /* 1. Check 2 orbits (t = 2 * order): orb(A) ^ orb(B) = (0,0,0, 1ULL<<61) */
    Vec252 target = {{0, 0, 0, 1ULL << 61}};
    int hits0 = 0, hits2 = 0;
    for (uint32_t idx = 0; idx < N; idx++) {
        Vec252 need = v_xor(vals[idx], target);
        uint32_t h = (uint32_t)(hash_v(need) & mask);
        while (ht[h].used) {
            if (ht[h].key.w[0] == need.w[0] && ht[h].key.w[1] == need.w[1] &&
                ht[h].key.w[2] == need.w[2] && ht[h].key.w[3] == need.w[3]) {
                uint32_t A = mats[idx], B = ht[h].mat;
                uint32_t S[16];
                for (int k = 0; k < order; k++) {
                    S[k] = mat_mul5(mat_mul5(Ps[k], A), Qs[k]);
                    S[order + k] = mat_mul5(mat_mul5(Ps[k], B), Qs[k]);
                }
                printf("\n*** EXACT SYMMETRY WITNESS FOUND! [%s] t=%d ***\n", name, 2 * order);
                printf("S_%d = {", 2 * order);
                for (int i = 0; i < 2 * order; i++) printf("0x%07x%s", S[i], i+1 < 2*order ? ", " : "");
                printf("}\n");
                fflush(stdout);
                int bad = verify_exhaustive_m5(S, 2 * order);
                printf("Exhaustive 2^25 check: bad=%d\n", bad);
                hits0++;
                goto done;
            }
            h = (h + 1) & mask;
        }
    }

    /* 2. If try_plus2 (for order=5 -> t=12), check 2 orbits + {0, C} for all nonzero fixed C!
     * Wait: for {0, C} + O(A) + O(B), since O(A) and O(B) have fixed-part 0,
     * the fixed-part of O(A)^O(B) is 0, while {0, C} has fixed-part C != 0!
     * So we must shift B by C (i.e. B' = B_comp ^ C, since order=5 is odd -> sum_k P^k C Q^k = 5*C = C!)
     * Wait: O(B_comp ^ C) is NOT in our comp_span table! So for each fixed C != 0, we check
     * O(B_comp ^ C) ^ minors(0) ^ minors(C) ^ target against ht!
     */
    if (try_plus2 && fd <= 6) {
        uint32_t nfix = 1u << fd;
        Vec252 m0 = minors252(0);
        for (uint32_t fidx = 1; fidx < nfix; fidx++) {
            uint32_t C = 0;
            uint32_t x = fidx;
            while (x) { int b = __builtin_ctz(x); C ^= fix_b[b]; x &= x - 1; }
            Vec252 base_t = v_xor(v_xor(target, m0), minors252(C));
            for (uint32_t idx = 0; idx < N; idx++) {
                uint32_t B = mats[idx] ^ C;
                Vec252 orbB = {{0, 0, 0, 0}};
                for (int k = 0; k < order; k++) {
                    uint32_t Bk = mat_mul5(mat_mul5(Ps[k], B), Qs[k]);
                    orbB = v_xor(orbB, minors252(Bk));
                }
                Vec252 need = v_xor(orbB, base_t);
                uint32_t h = (uint32_t)(hash_v(need) & mask);
                while (ht[h].used) {
                    if (ht[h].key.w[0] == need.w[0] && ht[h].key.w[1] == need.w[1] &&
                        ht[h].key.w[2] == need.w[2] && ht[h].key.w[3] == need.w[3]) {
                        uint32_t A = ht[h].mat;
                        uint32_t S[16];
                        S[0] = 0; S[1] = C;
                        for (int k = 0; k < order; k++) {
                            S[2 + k] = mat_mul5(mat_mul5(Ps[k], A), Qs[k]);
                            S[2 + order + k] = mat_mul5(mat_mul5(Ps[k], B), Qs[k]);
                        }
                        printf("\n*** EXACT SYMMETRY WITNESS FOUND! [%s + 2fix] t=%d ***\n", name, 2 * order + 2);
                        printf("S_%d = {", 2 * order + 2);
                        for (int i = 0; i < 2 * order + 2; i++) printf("0x%07x%s", S[i], i+1 < 2*order+2 ? ", " : "");
                        printf("}\n");
                        fflush(stdout);
                        int bad = verify_exhaustive_m5(S, 2 * order + 2);
                        printf("Exhaustive 2^25 check: bad=%d\n", bad);
                        hits2++;
                        goto done;
                    }
                    h = (h + 1) & mask;
                }
            }
        }
    }

done:
    {
        double dt = (double)(clock() - t0) / CLOCKS_PER_SEC;
        printf("[%s] order=%d fix_dim=%d comp_dim=%d (N=%u): t=%d hits=%d%s (%.2fs)\n",
               name, order, fd, cd, N, 2*order, hits0,
               try_plus2 ? (hits2 ? " [+2fix HIT!]" : " [+2fix: 0]") : "", dt);
        fflush(stdout);
    }
    free(ht); free(vals); free(mats);
    return hits0 + hits2;
}

static uint32_t mat_from_rows(const uint8_t r[5]) {
    return (uint32_t)r[0] | ((uint32_t)r[1]<<5) | ((uint32_t)r[2]<<10) |
           ((uint32_t)r[3]<<15) | ((uint32_t)r[4]<<20);
}

int main(void) {
    init_luts();
    /* Z_7: companion of x^3+x+1 in top 3x3 + I_2 */
    const uint8_t rP7[5] = {2, 4, 3, 8, 16};
    uint32_t P7 = mat_from_rows(rP7);
    for (int r = 1; r <= 6; r++) {
        char buf[32];
        snprintf(buf, sizeof(buf), "Z7(P, P^%d)", r);
        if (run_mitm_action(buf, P7, mat_pow5(P7, r), 7, 0)) return 0;
    }

    /* Z_5: 5-cycle */
    const uint8_t rP5[5] = {2, 4, 8, 16, 1};
    uint32_t P5 = mat_from_rows(rP5);
    for (int r = 1; r <= 4; r++) {
        char buf[32];
        snprintf(buf, sizeof(buf), "Z5cyc(P, P^%d)", r);
        if (run_mitm_action(buf, P5, mat_pow5(P5, r), 5, 1)) return 0;
    }

    /* Z_5(4+1): companion of x^4+x^3+x^2+x+1 + I_1 */
    const uint8_t rP5b[5] = {2, 4, 8, 15, 16};
    uint32_t P5b = mat_from_rows(rP5b);
    for (int r = 1; r <= 4; r++) {
        char buf[32];
        snprintf(buf, sizeof(buf), "Z5(4+1)(P, P^%d)", r);
        if (run_mitm_action(buf, P5b, mat_pow5(P5b, r), 5, 1)) return 0;
    }
    return 0;
}
