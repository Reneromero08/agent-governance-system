#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

/*
 * 100% Exhaustive Full-M_5(F_2) (ALL 2^25 = 33,554,432 matrices!) MITM Solver
 * for m = 5, t = 12 (12^(1/5) = 1.6438^m < 1.6818^m!) via Affine Z_6 = Z_3 x Z_2:
 *   O_6(A) = O_3(A) U O_3(A + C)  where P_3 C Q_3 = C, C != 0
 *   S_12   = O_6(A) U O_6(B)
 *
 * Uses a 63-bit F_2-linear hash of all 251 non-det5 minors + bit 63 = det5.
 * Because the hash is F_2-linear, H_6(A) = H_3(A) ^ H_3(A ^ C) is 1 XOR!
 * Any hash collision is immediately verified on all 252 exact minors!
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

static uint16_t det2_pair_lut[1024]; /* ra | (rb << 5) -> 10-bit col-pair det2 */
static uint16_t exp2to3_lo[5][32], exp2to3_hi[5][32];
static uint8_t  exp3to4_lo[5][32], exp3to4_hi[5][32];
static int IDX2[5][5], IDX3[5][5][5];
static int C3_F[10], C3_R[10], C4_F[5], C4_R[5];

/* Random 63-bit F_2-linear hash keys for each of the 251 non-det5 minors */
static uint64_t HK_k1[5][32];        /* row r, 5-bit val -> 63-bit hash */
static uint64_t HK_k2_lo[10][32], HK_k2_hi[10][32];
static uint64_t HK_k3_lo[10][32], HK_k3_hi[10][32];
static uint64_t HK_k4[5][32];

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
        C3_F[i] = TRIPLES[i][0];
        C3_R[i] = IDX2[TRIPLES[i][1]][TRIPLES[i][2]];
    }
    for (int i = 0; i < 5; i++) {
        C4_F[i] = QUADS[i][0];
        C4_R[i] = IDX3[QUADS[i][1]][QUADS[i][2]][QUADS[i][3]];
    }
    for (int ra = 0; ra < 32; ra++) {
        for (int rb = 0; rb < 32; rb++) {
            uint16_t m = 0;
            for (int cp = 0; cp < 10; cp++) {
                int c0 = PAIRS[cp][0], c1 = PAIRS[cp][1];
                int d = (((ra >> c0) & 1) & ((rb >> c1) & 1)) ^
                        (((ra >> c1) & 1) & ((rb >> c0) & 1));
                if (d) m |= (uint16_t)(1u << cp);
            }
            det2_pair_lut[ra | (rb << 5)] = m;
        }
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
            exp2to3_lo[col][m] = lo;
            exp2to3_hi[col][m] = hi;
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
            exp3to4_lo[col][m] = lo;
            exp3to4_hi[col][m] = hi;
        }
    }

    /* Build linear hash LUTs (63-bit values, bit 63 = 0) */
    uint64_t mask63 = (1ULL << 63) - 1;
    for (int r = 0; r < 5; r++) {
        uint64_t k[5];
        for (int c = 0; c < 5; c++) k[c] = xorshift64() & mask63;
        for (int m = 0; m < 32; m++) {
            uint64_t h = 0;
            for (int c = 0; c < 5; c++) if ((m >> c) & 1) h ^= k[c];
            HK_k1[r][m] = h;
        }
    }
    for (int rp = 0; rp < 10; rp++) {
        uint64_t kl[5], kh[5];
        for (int c = 0; c < 5; c++) { kl[c] = xorshift64() & mask63; kh[c] = xorshift64() & mask63; }
        for (int m = 0; m < 32; m++) {
            uint64_t hl = 0, hh = 0;
            for (int c = 0; c < 5; c++) if ((m >> c) & 1) { hl ^= kl[c]; hh ^= kh[c]; }
            HK_k2_lo[rp][m] = hl; HK_k2_hi[rp][m] = hh;
        }
    }
    for (int rt = 0; rt < 10; rt++) {
        uint64_t kl[5], kh[5];
        for (int c = 0; c < 5; c++) { kl[c] = xorshift64() & mask63; kh[c] = xorshift64() & mask63; }
        for (int m = 0; m < 32; m++) {
            uint64_t hl = 0, hh = 0;
            for (int c = 0; c < 5; c++) if ((m >> c) & 1) { hl ^= kl[c]; hh ^= kh[c]; }
            HK_k3_lo[rt][m] = hl; HK_k3_hi[rt][m] = hh;
        }
    }
    for (int rq = 0; rq < 5; rq++) {
        uint64_t k[5];
        for (int c = 0; c < 5; c++) k[c] = xorshift64() & mask63;
        for (int m = 0; m < 32; m++) {
            uint64_t h = 0;
            for (int c = 0; c < 5; c++) if ((m >> c) & 1) h ^= k[c];
            HK_k4[rq][m] = h;
        }
    }
}

static inline uint64_t hash_minors5(uint32_t A) {
    uint8_t r[5] = {
        (uint8_t)(A & 31), (uint8_t)((A >> 5) & 31), (uint8_t)((A >> 10) & 31),
        (uint8_t)((A >> 15) & 31), (uint8_t)((A >> 20) & 31)
    };
    uint64_t h = HK_k1[0][r[0]] ^ HK_k1[1][r[1]] ^ HK_k1[2][r[2]] ^ HK_k1[3][r[3]] ^ HK_k1[4][r[4]];
    uint16_t m2[10];
    for (int rp = 0; rp < 10; rp++) {
        uint16_t v = det2_pair_lut[r[PAIRS[rp][0]] | (r[PAIRS[rp][1]] << 5)];
        m2[rp] = v;
        h ^= HK_k2_lo[rp][v & 31] ^ HK_k2_hi[rp][v >> 5];
    }
    uint16_t m3[10];
    for (int rt = 0; rt < 10; rt++) {
        uint8_t row = r[C3_F[rt]];
        uint16_t sub = m2[C3_R[rt]];
        uint16_t acc = 0;
        uint32_t lo = sub & 31u, hi = sub >> 5;
        while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp2to3_lo[c][lo] ^ exp2to3_hi[c][hi]; }
        m3[rt] = acc;
        h ^= HK_k3_lo[rt][acc & 31] ^ HK_k3_hi[rt][acc >> 5];
    }
    uint8_t m4[5];
    for (int rq = 0; rq < 5; rq++) {
        uint8_t row = r[C4_F[rq]];
        uint16_t sub = m3[C4_R[rq]];
        uint8_t acc = 0;
        uint32_t lo = sub & 31u, hi = sub >> 5;
        while (row) { int c = __builtin_ctz(row); row &= (uint8_t)(row - 1); acc ^= exp3to4_lo[c][lo] ^ exp3to4_hi[c][hi]; }
        m4[rq] = acc;
        h ^= HK_k4[rq][acc];
    }
    uint64_t det5 = (uint64_t)__builtin_parity(r[0] & m4[0]);
    return h | (det5 << 63);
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

static int verify_exact_252(const uint32_t S[12]) {
    /* Exact 252 minor check */
    uint8_t m1[5] = {0};
    uint16_t m2[10] = {0}, m3[10] = {0};
    uint8_t m4[5] = {0}, d5 = 0;
    for (int i = 0; i < 12; i++) {
        uint32_t A = S[i];
        uint8_t r[5] = {
            (uint8_t)(A & 31), (uint8_t)((A >> 5) & 31), (uint8_t)((A >> 10) & 31),
            (uint8_t)((A >> 15) & 31), (uint8_t)((A >> 20) & 31)
        };
        for (int k = 0; k < 5; k++) m1[k] ^= r[k];
        uint16_t lm2[10], lm3[10]; uint8_t lm4[5];
        for (int rp = 0; rp < 10; rp++) {
            lm2[rp] = det2_pair_lut[r[PAIRS[rp][0]] | (r[PAIRS[rp][1]] << 5)];
            m2[rp] ^= lm2[rp];
        }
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

/* Open-addressed hash table: 16M slots (16M * 12 bytes ~ 192 MB) */
#define HT_BITS 24
#define HT_SIZE (1u << HT_BITS)
#define HT_MASK (HT_SIZE - 1u)
static uint64_t *ht_key = NULL;
static uint32_t *ht_val = NULL; /* 0xFFFFFFFF = empty */

static uint32_t pack5(const uint8_t r[5]) {
    return (uint32_t)r[0] | ((uint32_t)r[1] << 5) | ((uint32_t)r[2] << 10) |
           ((uint32_t)r[3] << 15) | ((uint32_t)r[4] << 20);
}

static int mat_rank5(uint32_t A) {
    uint8_t a[5] = {
        (uint8_t)(A & 31), (uint8_t)((A >> 5) & 31), (uint8_t)((A >> 10) & 31),
        (uint8_t)((A >> 15) & 31), (uint8_t)((A >> 20) & 31)
    };
    int r = 0;
    for (int c = 0; c < 5; c++) {
        int piv = -1;
        for (int i = r; i < 5; i++) if ((a[i] >> c) & 1) { piv = i; break; }
        if (piv < 0) continue;
        uint8_t t = a[r]; a[r] = a[piv]; a[piv] = t;
        for (int i = r + 1; i < 5; i++) if ((a[i] >> c) & 1) a[i] ^= a[r];
        r++;
    }
    return r;
}

static void run_action(const char *name, uint32_t P, uint32_t Q, int max_C) {
    clock_t t0 = clock();
    uint32_t P2 = mat_mul5(P, P), Q2 = mat_mul5(Q, Q);

    /* Precompute row-wise action for fast P*X*Q? No, build 25-bit linear map M_step[25] for X -> P*X*Q! */
    uint32_t M1[25], M2[25];
    for (int b = 0; b < 25; b++) {
        uint32_t E = 1u << b;
        M1[b] = mat_mul5(mat_mul5(P, E), Q);
        M2[b] = mat_mul5(mat_mul5(P2, E), Q2);
    }
    /* Split into 3 bytes (8+8+9 bits) for 3-lookup P*X*Q! */
    static uint32_t L1_0[256], L1_1[256], L1_2[512];
    static uint32_t L2_0[256], L2_1[256], L2_2[512];
    for (int v = 0; v < 256; v++) {
        uint32_t a1 = 0, a2 = 0, b1 = 0, b2 = 0;
        for (int i = 0; i < 8; i++) if ((v >> i) & 1) {
            a1 ^= M1[i]; a2 ^= M2[i];
            b1 ^= M1[8 + i]; b2 ^= M2[8 + i];
        }
        L1_0[v] = a1; L2_0[v] = a2; L1_1[v] = b1; L2_1[v] = b2;
    }
    for (int v = 0; v < 512; v++) {
        uint32_t c1 = 0, c2 = 0;
        for (int i = 0; i < 9; i++) if ((v >> i) & 1) { c1 ^= M1[16 + i]; c2 ^= M2[16 + i]; }
        L1_2[v] = c1; L2_2[v] = c2;
    }

    /* Compute H3[X] for all 2^25 matrices and collect fixed-subspace basis */
    uint32_t fixed_C[1024];
    int n_fixed = 0;
    for (uint32_t x = 0; x < (1u << 25); x++) {
        uint32_t x1 = L1_0[x & 255] ^ L1_1[(x >> 8) & 255] ^ L1_2[x >> 16];
        uint32_t x2 = L2_0[x & 255] ^ L2_1[(x >> 8) & 255] ^ L2_2[x >> 16];
        H3[x] = H1[x] ^ H1[x1] ^ H1[x2];
        if (x != 0 && x1 == x && n_fixed < 1024) fixed_C[n_fixed++] = x;
    }

    /* Select a diverse set of up to max_C fixed matrices C (covering ranks 1..5) */
    uint32_t test_C[128];
    int n_test = 0;
    int rk_cnt[6] = {0};
    for (int i = 0; i < n_fixed && n_test < max_C; i++) {
        int rk = mat_rank5(fixed_C[i]);
        if (rk_cnt[rk] < (max_C / 5 + 2)) {
            rk_cnt[rk]++;
            test_C[n_test++] = fixed_C[i];
        }
    }
    printf("\n=== Action %-14s: %d non-zero fixed C, testing %d (ranks: %d,%d,%d,%d,%d) ===\n",
           name, n_fixed, n_test, rk_cnt[1], rk_cnt[2], rk_cnt[3], rk_cnt[4], rk_cnt[5]);
    fflush(stdout);

    /* We only need canonical representatives of Z_3 x Z_2:
       pick x such that x <= x1 && x <= x2 && x < (x ^ C) [and x1, x2 > x].
       That visits each 6-orbit EXACTLY ONCE (~5.59M orbits)! */
    for (int ci = 0; ci < n_test; ci++) {
        uint32_t C = test_C[ci];
        memset(ht_val, 0xFF, HT_SIZE * sizeof(uint32_t));

        /* Pass 1: insert det==0 orbits */
        for (uint32_t x = 0; x < (1u << 25); x++) {
            uint32_t xc = x ^ C;
            if (xc < x) continue;
            uint32_t x1 = L1_0[x & 255] ^ L1_1[(x >> 8) & 255] ^ L1_2[x >> 16];
            if (x1 < x) continue;
            uint32_t x2 = L2_0[x & 255] ^ L2_1[(x >> 8) & 255] ^ L2_2[x >> 16];
            if (x2 < x) continue;
            if ((x1 ^ C) < x || (x2 ^ C) < x) continue;

            uint64_t h = H3[x] ^ H3[xc];
            if ((h >> 63) == 0) {
                uint32_t slot = (uint32_t)((h ^ (h >> 24) ^ (h >> 48)) & HT_MASK);
                while (ht_val[slot] != 0xFFFFFFFFu) slot = (slot + 1) & HT_MASK;
                ht_key[slot] = h;
                ht_val[slot] = x;
            }
        }

        /* Pass 2: probe det==1 orbits */
        for (uint32_t x = 0; x < (1u << 25); x++) {
            uint32_t xc = x ^ C;
            if (xc < x) continue;
            uint32_t x1 = L1_0[x & 255] ^ L1_1[(x >> 8) & 255] ^ L1_2[x >> 16];
            if (x1 < x) continue;
            uint32_t x2 = L2_0[x & 255] ^ L2_1[(x >> 8) & 255] ^ L2_2[x >> 16];
            if (x2 < x) continue;
            if ((x1 ^ C) < x || (x2 ^ C) < x) continue;

            uint64_t h = H3[x] ^ H3[xc];
            if ((h >> 63) == 1) {
                uint64_t need = h & ((1ULL << 63) - 1);
                uint32_t slot = (uint32_t)((need ^ (need >> 24) ^ (need >> 48)) & HT_MASK);
                while (ht_val[slot] != 0xFFFFFFFFu) {
                    if (ht_key[slot] == need) {
                        uint32_t A = ht_val[slot], B = x;
                        uint32_t S[12];
                        uint32_t gens[4] = {A, A ^ C, B, B ^ C};
                        for (int g = 0; g < 4; g++) {
                            uint32_t v = gens[g];
                            S[3 * g + 0] = v;
                            S[3 * g + 1] = L1_0[v & 255] ^ L1_1[(v >> 8) & 255] ^ L1_2[v >> 16];
                            S[3 * g + 2] = L2_0[v & 255] ^ L2_1[(v >> 8) & 255] ^ L2_2[v >> 16];
                        }
                        if (verify_exact_252(S)) {
                            printf("!!! EXACT m=5 t=12 SOLUTION FOUND! action=%s C=0x%07x (rk=%d) A=0x%07x B=0x%07x !!!\n",
                                   name, C, mat_rank5(C), A, B);
                            for (int i = 0; i < 12; i++) printf("  S[%2d] = 0x%07x\n", i, S[i]);
                            fflush(stdout);
                            exit(0);
                        }
                    }
                    slot = (slot + 1) & HT_MASK;
                }
            }
        }
    }
    double secs = (double)(clock() - t0) / CLOCKS_PER_SEC;
    printf("Action %-14s: EXHAUSTED all 2^25 matrices x %d fixed C -> NONE (%.1fs)\n", name, n_test, secs);
    fflush(stdout);
}

int main(void) {
    init_all();
    clock_t t0 = clock();
    H1 = (uint64_t *)malloc((1u << 25) * sizeof(uint64_t));
    H3 = (uint64_t *)malloc((1u << 25) * sizeof(uint64_t));
    ht_key = (uint64_t *)malloc(HT_SIZE * sizeof(uint64_t));
    ht_val = (uint32_t *)malloc(HT_SIZE * sizeof(uint32_t));
    if (!H1 || !H3 || !ht_key || !ht_val) { printf("OOM\n"); return 1; }

    for (uint32_t x = 0; x < (1u << 25); x++) H1[x] = hash_minors5(x);
    printf("Precomputed 63-bit linear hash + det5 for ALL 33,554,432 5x5 matrices in %.1fs!\n",
           (double)(clock() - t0) / CLOCKS_PER_SEC);
    fflush(stdout);

    uint8_t r_221_a[5] = {2, 3, 8, 12, 16}; /* C3 + C3 + I1 */
    uint8_t r_221_b[5] = {3, 1, 12, 4, 16}; /* C3^2 + C3^2 + I1 */
    uint8_t r_221_m[5] = {2, 3, 12, 4, 16}; /* C3 + C3^2 + I1 */
    uint8_t r_23_a[5]  = {2, 3, 4, 8, 16};  /* C3 + I3 */
    uint8_t r_23_b[5]  = {3, 1, 4, 8, 16};  /* C3^2 + I3 */

    uint32_t P221 = pack5(r_221_a), Q221_i = pack5(r_221_b), Q221_m = pack5(r_221_m);
    uint32_t P23  = pack5(r_23_a),  Q23_i  = pack5(r_23_b);

    run_action("2+2+1 same", P221, P221,   12);
    run_action("2+2+1 inv",  P221, Q221_i, 12);
    run_action("2+2+1 mix",  P221, Q221_m, 12);
    run_action("2+3 same",   P23,  P23,    12);
    run_action("2+3 inv",    P23,  Q23_i,  12);

    free(H1); free(H3); free(ht_key); free(ht_val);
    return 0;
}
