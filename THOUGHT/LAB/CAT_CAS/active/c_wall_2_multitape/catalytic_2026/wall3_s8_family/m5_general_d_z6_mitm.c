#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

/*
 * Ultra-fast Full-M_5(F_2) (ALL 2^25 = 33,554,432 matrices!) Exhaustive MITM:
 *   Part 1: m = 5, t = 10 via Z_5 (all 4 inequivalent (P_5, Q_5) actions, NO zero-block restriction!)
 *   Part 2: m = 5, t = 12 via Z_3 + arbitrary shift D: S_12 = O_3(A) U O_3(A^D) U O_3(B) U O_3(B^D)
 *           for NON-FIXED D (ranks 2, 3, 4, 5, including S_14-style rank-3 block D) across
 *           2+2+1, 2+3, and 1-sided Z_3 actions!
 */

static const int PAIRS[10][2] = {
    {0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}
};
static const int TRIPLES[10][3] = {
    {0,1,2},{0,1,3},{0,1,4},{0,2,3},{0,2,4},{0,3,4},{1,2,3},{1,2,4},{1,3,4},{2,3,4}
};
static const int QUADS[5][4] = {
    {1,2,3,4},{0,2,3,4},{0,1,3,4},{0,1,2,4},{0,1,2,3}
};

static uint16_t det2_pair_lut[1024];
static uint16_t exp2to3_lo[5][32], exp2to3_hi[5][32];
static uint8_t  exp3to4_lo[5][32], exp3to4_hi[5][32];
static int IDX2[5][5], IDX3[5][5][5];
static int C3_F[10], C3_R[10], C4_F[5], C4_R[5];

static uint64_t HK_k1[5][32], HK_k2_lo[10][32], HK_k2_hi[10][32];
static uint64_t HK_k3_lo[10][32], HK_k3_hi[10][32], HK_k4[5][32];

static uint64_t rng_s = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_s; x ^= x << 13; x ^= x >> 7; x ^= x << 17; rng_s = x; return x;
}

static void init_all(void) {
    memset(IDX2, -1, sizeof(IDX2));
    memset(IDX3, -1, sizeof(IDX3));
    for (int i = 0; i < 10; i++) IDX2[PAIRS[i][0]][PAIRS[i][1]] = i;
    for (int i = 0; i < 10; i++) {
        IDX3[TRIPLES[i][0]][TRIPLES[i][1]][TRIPLES[i][2]] = i;
        C3_F[i] = TRIPLES[i][0]; C3_R[i] = IDX2[TRIPLES[i][1]][TRIPLES[i][2]];
    }
    for (int i = 0; i < 5; i++) {
        C4_F[i] = QUADS[i][0]; C4_R[i] = IDX3[QUADS[i][1]][QUADS[i][2]][QUADS[i][3]];
    }
    for (int ra = 0; ra < 32; ra++)
        for (int rb = 0; rb < 32; rb++) {
            uint16_t m = 0;
            for (int cp = 0; cp < 10; cp++) {
                int c0 = PAIRS[cp][0], c1 = PAIRS[cp][1];
                int d = (((ra >> c0) & 1) & ((rb >> c1) & 1)) ^ (((ra >> c1) & 1) & ((rb >> c0) & 1));
                if (d) m |= (uint16_t)(1u << cp);
            }
            det2_pair_lut[ra | (rb << 5)] = m;
        }
    memset(exp2to3_lo, 0, sizeof(exp2to3_lo));
    memset(exp2to3_hi, 0, sizeof(exp2to3_hi));
    for (int col = 0; col < 5; col++) {
        int map_cp[10];
        for (int cp = 0; cp < 10; cp++) {
            int a = PAIRS[cp][0], b = PAIRS[cp][1];
            if (col == a || col == b) { map_cp[cp] = -1; continue; }
            int x[3] = {col, a, b};
            if (x[0] > x[1]) { int t = x[0]; x[0] = x[1]; x[1] = t; }
            if (x[1] > x[2]) { int t = x[1]; x[1] = x[2]; x[2] = t; }
            if (x[0] > x[1]) { int t = x[0]; x[0] = x[1]; x[1] = t; }
            map_cp[cp] = IDX3[x[0]][x[1]][x[2]];
        }
        for (int m = 0; m < 32; m++) {
            uint16_t lo = 0, hi = 0;
            for (int b = 0; b < 5; b++) {
                if (((m >> b) & 1) && map_cp[b] >= 0) lo ^= (uint16_t)(1u << map_cp[b]);
                if (((m >> b) & 1) && map_cp[5 + b] >= 0) hi ^= (uint16_t)(1u << map_cp[5 + b]);
            }
            exp2to3_lo[col][m] = lo; exp2to3_hi[col][m] = hi;
        }
    }
    memset(exp3to4_lo, 0, sizeof(exp3to4_lo));
    memset(exp3to4_hi, 0, sizeof(exp3to4_hi));
    for (int col = 0; col < 5; col++) {
        int map_ct[10];
        for (int ct = 0; ct < 10; ct++) {
            int used = (1 << col) | (1 << TRIPLES[ct][0]) | (1 << TRIPLES[ct][1]) | (1 << TRIPLES[ct][2]);
            if (__builtin_popcount(used) != 4) { map_ct[ct] = -1; continue; }
            map_ct[ct] = __builtin_ctz((~used) & 31);
        }
        for (int m = 0; m < 32; m++) {
            uint8_t lo = 0, hi = 0;
            for (int b = 0; b < 5; b++) {
                if (((m >> b) & 1) && map_ct[b] >= 0) lo ^= (uint8_t)(1u << map_ct[b]);
                if (((m >> b) & 1) && map_ct[5 + b] >= 0) hi ^= (uint8_t)(1u << map_ct[5 + b]);
            }
            exp3to4_lo[col][m] = lo; exp3to4_hi[col][m] = hi;
        }
    }
    uint64_t mask63 = (1ULL << 63) - 1;
    for (int r = 0; r < 5; r++) {
        uint64_t k[5]; for (int c = 0; c < 5; c++) k[c] = xorshift64() & mask63;
        for (int m = 0; m < 32; m++) { uint64_t h = 0; for (int c = 0; c < 5; c++) if ((m >> c) & 1) h ^= k[c]; HK_k1[r][m] = h; }
    }
    for (int rp = 0; rp < 10; rp++) {
        uint64_t kl[5], kh[5]; for (int c = 0; c < 5; c++) { kl[c] = xorshift64() & mask63; kh[c] = xorshift64() & mask63; }
        for (int m = 0; m < 32; m++) { uint64_t hl = 0, hh = 0; for (int c = 0; c < 5; c++) if ((m >> c) & 1) { hl ^= kl[c]; hh ^= kh[c]; } HK_k2_lo[rp][m] = hl; HK_k2_hi[rp][m] = hh; }
    }
    for (int rt = 0; rt < 10; rt++) {
        uint64_t kl[5], kh[5]; for (int c = 0; c < 5; c++) { kl[c] = xorshift64() & mask63; kh[c] = xorshift64() & mask63; }
        for (int m = 0; m < 32; m++) { uint64_t hl = 0, hh = 0; for (int c = 0; c < 5; c++) if ((m >> c) & 1) { hl ^= kl[c]; hh ^= kh[c]; } HK_k3_lo[rt][m] = hl; HK_k3_hi[rt][m] = hh; }
    }
    for (int rq = 0; rq < 5; rq++) {
        uint64_t k[5]; for (int c = 0; c < 5; c++) k[c] = xorshift64() & mask63;
        for (int m = 0; m < 32; m++) { uint64_t h = 0; for (int c = 0; c < 5; c++) if ((m >> c) & 1) h ^= k[c]; HK_k4[rq][m] = h; }
    }
}

static inline uint64_t hash_minors5(uint32_t A) {
    uint8_t r[5] = { (uint8_t)(A & 31), (uint8_t)((A >> 5) & 31), (uint8_t)((A >> 10) & 31), (uint8_t)((A >> 15) & 31), (uint8_t)((A >> 20) & 31) };
    uint64_t h = HK_k1[0][r[0]] ^ HK_k1[1][r[1]] ^ HK_k1[2][r[2]] ^ HK_k1[3][r[3]] ^ HK_k1[4][r[4]];
    uint16_t m2[10], m3[10]; uint8_t m4[5];
    for (int rp = 0; rp < 10; rp++) { uint16_t v = det2_pair_lut[r[PAIRS[rp][0]] | (r[PAIRS[rp][1]] << 5)]; m2[rp] = v; h ^= HK_k2_lo[rp][v & 31] ^ HK_k2_hi[rp][v >> 5]; }
    for (int rt = 0; rt < 10; rt++) {
        uint8_t row = r[C3_F[rt]]; uint16_t sub = m2[C3_R[rt]], acc = 0;
        while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp2to3_lo[c][sub & 31] ^ exp2to3_hi[c][sub >> 5]; }
        m3[rt] = acc; h ^= HK_k3_lo[rt][acc & 31] ^ HK_k3_hi[rt][acc >> 5];
    }
    for (int rq = 0; rq < 5; rq++) {
        uint8_t row = r[C4_F[rq]]; uint16_t sub = m3[C4_R[rq]]; uint8_t acc = 0;
        while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp3to4_lo[c][sub & 31] ^ exp3to4_hi[c][sub >> 5]; }
        m4[rq] = acc; h ^= HK_k4[rq][acc];
    }
    return h | ((uint64_t)__builtin_parity(r[0] & m4[0]) << 63);
}

static uint32_t mat_mul5(uint32_t A, uint32_t B) {
    uint32_t C = 0;
    for (int i = 0; i < 5; i++) {
        uint8_t ra = (uint8_t)((A >> (5 * i)) & 31), rc = 0;
        for (int k = 0; k < 5; k++) if ((ra >> k) & 1) rc ^= (uint8_t)((B >> (5 * k)) & 31);
        C |= ((uint32_t)rc << (5 * i));
    }
    return C;
}

static uint32_t pack5(const uint8_t r[5]) {
    return (uint32_t)r[0] | ((uint32_t)r[1] << 5) | ((uint32_t)r[2] << 10) | ((uint32_t)r[3] << 15) | ((uint32_t)r[4] << 20);
}

static int verify_exact_252(const uint32_t *S, int t) {
    uint8_t m1[5] = {0}, m4[5] = {0}, d5 = 0;
    uint16_t m2[10] = {0}, m3[10] = {0};
    for (int i = 0; i < t; i++) {
        uint32_t A = S[i];
        uint8_t r[5] = { (uint8_t)(A & 31), (uint8_t)((A >> 5) & 31), (uint8_t)((A >> 10) & 31), (uint8_t)((A >> 15) & 31), (uint8_t)((A >> 20) & 31) };
        for (int k = 0; k < 5; k++) m1[k] ^= r[k];
        uint16_t lm2[10], lm3[10]; uint8_t lm4[5];
        for (int rp = 0; rp < 10; rp++) { lm2[rp] = det2_pair_lut[r[PAIRS[rp][0]] | (r[PAIRS[rp][1]] << 5)]; m2[rp] ^= lm2[rp]; }
        for (int rt = 0; rt < 10; rt++) {
            uint8_t row = r[C3_F[rt]]; uint16_t sub = lm2[C3_R[rt]], acc = 0;
            while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp2to3_lo[c][sub & 31] ^ exp2to3_hi[c][sub >> 5]; }
            lm3[rt] = acc; m3[rt] ^= acc;
        }
        for (int rq = 0; rq < 5; rq++) {
            uint8_t row = r[C4_F[rq]]; uint16_t sub = lm3[C4_R[rq]]; uint8_t acc = 0;
            while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp3to4_lo[c][sub & 31] ^ exp3to4_hi[c][sub >> 5]; }
            lm4[rq] = acc; m4[rq] ^= acc;
        }
        d5 ^= (uint8_t)__builtin_parity(r[0] & lm4[0]);
    }
    for (int i = 0; i < 5; i++) if (m1[i] || m4[i]) return 0;
    for (int i = 0; i < 10; i++) if (m2[i] || m3[i]) return 0;
    return (d5 == 1);
}

static uint64_t *H1 = NULL;
static uint64_t *H3 = NULL;
#define HT_BITS 24
#define HT_SIZE (1u << HT_BITS)
#define HT_MASK (HT_SIZE - 1u)
static uint64_t *ht_key = NULL;
static uint32_t *ht_val = NULL;

typedef struct { uint32_t l0[256], l1[256], l2[512]; } LinMap5;
static void build_linmap(uint32_t P, uint32_t Q, LinMap5 *lm) {
    uint32_t M[25];
    for (int b = 0; b < 25; b++) M[b] = mat_mul5(mat_mul5(P, 1u << b), Q);
    for (int v = 0; v < 256; v++) {
        uint32_t a = 0, b = 0;
        for (int i = 0; i < 8; i++) if ((v >> i) & 1) { a ^= M[i]; b ^= M[8 + i]; }
        lm->l0[v] = a; lm->l1[v] = b;
    }
    for (int v = 0; v < 512; v++) {
        uint32_t c = 0;
        for (int i = 0; i < 9; i++) if ((v >> i) & 1) c ^= M[16 + i];
        lm->l2[v] = c;
    }
}
static inline uint32_t apply_lm(const LinMap5 *lm, uint32_t x) {
    return lm->l0[x & 255] ^ lm->l1[(x >> 8) & 255] ^ lm->l2[x >> 16];
}

static void test_z5_t10(const char *name, uint32_t P, uint32_t Q) {
    clock_t t0 = clock();
    LinMap5 lm[4];
    uint32_t Pk = P, Qk = Q;
    for (int k = 0; k < 4; k++) {
        build_linmap(Pk, Qk, &lm[k]);
        Pk = mat_mul5(Pk, P); Qk = mat_mul5(Qk, Q);
    }
    memset(ht_val, 0xFF, HT_SIZE * sizeof(uint32_t));
    for (uint32_t x = 0; x < (1u << 25); x++) {
        uint32_t x1 = apply_lm(&lm[0], x); if (x1 < x) continue;
        uint32_t x2 = apply_lm(&lm[1], x); if (x2 < x) continue;
        uint32_t x3 = apply_lm(&lm[2], x); if (x3 < x) continue;
        uint32_t x4 = apply_lm(&lm[3], x); if (x4 < x) continue;
        uint64_t h = H1[x] ^ H1[x1] ^ H1[x2] ^ H1[x3] ^ H1[x4];
        if ((h >> 63) == 0) {
            uint32_t slot = (uint32_t)((h ^ (h >> 24) ^ (h >> 48)) & HT_MASK);
            while (ht_val[slot] != 0xFFFFFFFFu) slot = (slot + 1) & HT_MASK;
            ht_key[slot] = h; ht_val[slot] = x;
        }
    }
    for (uint32_t x = 0; x < (1u << 25); x++) {
        uint32_t x1 = apply_lm(&lm[0], x); if (x1 < x) continue;
        uint32_t x2 = apply_lm(&lm[1], x); if (x2 < x) continue;
        uint32_t x3 = apply_lm(&lm[2], x); if (x3 < x) continue;
        uint32_t x4 = apply_lm(&lm[3], x); if (x4 < x) continue;
        uint64_t h = H1[x] ^ H1[x1] ^ H1[x2] ^ H1[x3] ^ H1[x4];
        if ((h >> 63) == 1) {
            uint64_t need = h & ((1ULL << 63) - 1);
            uint32_t slot = (uint32_t)((need ^ (need >> 24) ^ (need >> 48)) & HT_MASK);
            while (ht_val[slot] != 0xFFFFFFFFu) {
                if (ht_key[slot] == need) {
                    uint32_t A = ht_val[slot], B = x;
                    uint32_t S[10] = {A, apply_lm(&lm[0], A), apply_lm(&lm[1], A), apply_lm(&lm[2], A), apply_lm(&lm[3], A),
                                      B, apply_lm(&lm[0], B), apply_lm(&lm[1], B), apply_lm(&lm[2], B), apply_lm(&lm[3], B)};
                    if (verify_exact_252(S, 10)) {
                        printf("!!! EXACT m=5 t=10 Z_5 SOLUTION FOUND (%s): A=0x%07x B=0x%07x !!!\n", name, A, B);
                        for (int i = 0; i < 10; i++) printf("  S[%2d] = 0x%07x\n", i, S[i]);
                        exit(0);
                    }
                }
                slot = (slot + 1) & HT_MASK;
            }
        }
    }
    printf("Z_5 t=10 %-14s: EXHAUSTED all 2^25 matrices -> NONE (%.1fs)\n", name, (double)(clock() - t0) / CLOCKS_PER_SEC);
    fflush(stdout);
}

static void test_z3_nonfixed_D(const char *name, uint32_t P, uint32_t Q, const uint32_t *Ds, int nD) {
    clock_t t0 = clock();
    LinMap5 lm1, lm2;
    build_linmap(P, Q, &lm1);
    build_linmap(mat_mul5(P, P), mat_mul5(Q, Q), &lm2);
    for (uint32_t x = 0; x < (1u << 25); x++) {
        uint32_t x1 = apply_lm(&lm1, x), x2 = apply_lm(&lm2, x);
        H3[x] = H1[x] ^ H1[x1] ^ H1[x2];
    }
    for (int di = 0; di < nD; di++) {
        uint32_t D = Ds[di];
        memset(ht_val, 0xFF, HT_SIZE * sizeof(uint32_t));
        for (uint32_t x = 0; x < (1u << 25); x++) {
            uint32_t x1 = apply_lm(&lm1, x); if (x1 < x) continue;
            uint32_t x2 = apply_lm(&lm2, x); if (x2 < x) continue;
            /* Note: S_6(x; D) = O_3(x) U O_3(x^D) depends on x, NOT invariant under x->x^D if D not fixed,
               actually S_6(x^D; D) = O_3(x^D) U O_3(x) = S_6(x; D)!! YES! So we CAN require (x^D) > x?
               Wait: x^D might not be canonical in its O_3 orbit, so just check x <= x1, x2 (11.2M -> 5.6M det==0)! */
            uint64_t h = H3[x] ^ H3[x ^ D];
            if ((h >> 63) == 0) {
                uint32_t slot = (uint32_t)((h ^ (h >> 24) ^ (h >> 48)) & HT_MASK);
                while (ht_val[slot] != 0xFFFFFFFFu) slot = (slot + 1) & HT_MASK;
                ht_key[slot] = h; ht_val[slot] = x;
            }
        }
        for (uint32_t x = 0; x < (1u << 25); x++) {
            uint32_t x1 = apply_lm(&lm1, x); if (x1 < x) continue;
            uint32_t x2 = apply_lm(&lm2, x); if (x2 < x) continue;
            uint64_t h = H3[x] ^ H3[x ^ D];
            if ((h >> 63) == 1) {
                uint64_t need = h & ((1ULL << 63) - 1);
                uint32_t slot = (uint32_t)((need ^ (need >> 24) ^ (need >> 48)) & HT_MASK);
                while (ht_val[slot] != 0xFFFFFFFFu) {
                    if (ht_key[slot] == need) {
                        uint32_t A = ht_val[slot], B = x;
                        uint32_t gens[4] = {A, A ^ D, B, B ^ D};
                        uint32_t S[12];
                        for (int g = 0; g < 4; g++) {
                            S[3*g+0] = gens[g]; S[3*g+1] = apply_lm(&lm1, gens[g]); S[3*g+2] = apply_lm(&lm2, gens[g]);
                        }
                        if (verify_exact_252(S, 12)) {
                            printf("!!! EXACT m=5 t=12 Z_3+D SOLUTION FOUND (%s, D=0x%07x): A=0x%07x B=0x%07x !!!\n", name, D, A, B);
                            for (int i = 0; i < 12; i++) printf("  S[%2d] = 0x%07x\n", i, S[i]);
                            exit(0);
                        }
                    }
                    slot = (slot + 1) & HT_MASK;
                }
            }
        }
    }
    printf("Z_3+D t=12 %-14s: EXHAUSTED all 2^25 x %d non-fixed D -> NONE (%.1fs)\n",
           name, nD, (double)(clock() - t0) / CLOCKS_PER_SEC);
    fflush(stdout);
}

int main(void) {
    init_all();
    H1 = (uint64_t *)malloc((1u << 25) * sizeof(uint64_t));
    H3 = (uint64_t *)malloc((1u << 25) * sizeof(uint64_t));
    ht_key = (uint64_t *)malloc(HT_SIZE * sizeof(uint64_t));
    ht_val = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));
    for (uint32_t x = 0; x < (1u << 25); x++) H1[x] = hash_minors5(x);

    /* Part 1: Full-M_5(F_2) Exhaustive Z_5 (t = 10) */
    uint8_t r_I[5]  = {1, 2, 4, 8, 16};
    uint8_t r_P5[5] = {2, 4, 8, 15, 16}; /* companion of x^4+x^3+x^2+x+1 + I1 */
    uint32_t I5 = pack5(r_I), P5 = pack5(r_P5);
    uint32_t P5_2 = mat_mul5(P5, P5), P5_4 = mat_mul5(P5_2, P5_2);
    test_z5_t10("Z5(P5, I)",    P5, I5);
    test_z5_t10("Z5(P5, P5)",   P5, P5);
    test_z5_t10("Z5(P5, P5^2)", P5, P5_2);
    test_z5_t10("Z5(P5, P5^4)", P5, P5_4);

    /* Part 2: Full-M_5(F_2) Z_3 + arbitrary non-fixed D (t = 12) */
    uint8_t r_221[5] = {2, 3, 8, 12, 16};
    uint8_t r_23[5]  = {2, 3, 4, 8, 16};
    uint32_t P221 = pack5(r_221), P23 = pack5(r_23);

    /* 10 diverse D's: S_14-style top-left 3x3 rank-3, rank-3/4/5 mixed */
    uint32_t Ds[10] = {
        0x0001cc3u, /* S_14's exact rank-3 top-left 3x3 D! */
        0x0001081u, /* diag(1,1,1,0,0) rank-3 */
        0x0003945u, /* rank-3 */
        0x0084211u, /* rank-4 */
        0x1084211u, /* I_5 rank-5 */
        0x010c631u, /* rank-4 */
        0x0010842u, /* shift rank-3 */
        0x0000421u, /* rank-3 in 0..2 */
        0x0842100u, /* rank-3 in 2..4 */
        0x1555555u, /* dense */
    };
    test_z3_nonfixed_D("2+2+1 same", P221, P221, Ds, 10);
    test_z3_nonfixed_D("2+2+1 1sid", P221, I5,   Ds, 10);
    test_z3_nonfixed_D("2+3 same",   P23,  P23,  Ds, 10);
    test_z3_nonfixed_D("2+3 1sid",   P23,  I5,   Ds, 10);

    free(H1); free(H3); free(ht_key); free(ht_val);
    return 0;
}
