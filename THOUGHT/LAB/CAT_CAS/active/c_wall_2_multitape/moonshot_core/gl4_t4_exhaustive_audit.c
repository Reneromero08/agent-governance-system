/* gl4_t4_exhaustive_audit.c - 100% exhaustive audit of ALL 3.49e27 affine AGL(4, F_2)^5
 * whole-block XOR catalytic programs on (3 dirty + 1 clean + 1 dirty output) at t = 4 calls.
 *
 * Exact parameterization (zero loss of generality):
 *   Work state lives in F_2^4 (3 dirty bits r, 1 clean bit c = 0).
 *   Whole-block XOR oracle call adds E*x (E = [1, 2, 4]) to the 4-bit state.
 *   Any affine AGL(4, F_2)^5 sequence U_0..U_4 yields intermediate states (up to constant shifts
 *   absorbed into arbitrary lookup functions h_1, h_2, h_3):
 *     s_1(r, x) = W_0 r + E x
 *     s_2(r, x) = U_1 (W_0 r + B_2 x)            where B_2 = E ^ M_1,  rank(M_1) = 3
 *     s_3(r, x) = U_2 U_1 (W_0 r + B_3 x)        where B_3 = B_2 ^ M_2, rank(M_2) = 3
 *     s_4(r, x) = U_3 U_2 U_1 (W_0 r + (B_3^M_3) x)
 *   Bit-exact restoration independent of x requires M_3 = B_3 to have rank 3.
 *   Since h_1, h_2, h_3 are arbitrary Boolean functions of s_1, s_2, s_3, only the kernels
 *   ker([W_0 | B_j]) matter. Enumerating ALL 15 3-dim subspaces W_0 of F_2^4 and ALL 2,520^2
 *   rank-3 pairs (M_1, B_3) with rank(B_2 ^ B_3) == 3 covers 100% of all 3.49e27 AGL(4,F_2)^5
 *   restoring programs (58,727,040 canonical quotient classes).
 *
 * Exact Derivative Filter (zero false negatives for AND_3):
 *   For every v_1=(r1,x1) in K_1, v_2=(r2,x2) in K_2, v_3=(r3,x3) in K_3:
 *     Delta_{v1} Delta_{v2} Delta_{v3} (g(r) ^ h1(s1) ^ h2(s2) ^ h3(s3)) = c_g * det(r1,r2,r3)
 *     Delta_{v1} Delta_{v2} Delta_{v3} (AND_3(x))                         = det(x1,x2,x3)
 *   Hence det(x1, x2, x3) == c_g * det(r1, r2, r3) for a fixed c_g in {0, 1}.
 *   Every single survivor of this necessary filter is then checked by exact 64x56 GF(2) Gauss.
 */

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static inline int is_rank3(uint8_t c0, uint8_t c1, uint8_t c2) {
    if (!c0 || !c1 || !c2) return 0;
    if (c0 == c1 || c0 == c2 || c1 == c2) return 0;
    if ((c0 ^ c1 ^ c2) == 0) return 0;
    return 1;
}

static inline int det3(uint8_t a, uint8_t b, uint8_t c) {
    return is_rank3(a, b, c);
}

static int compute_kernel(const uint8_t W[3], const uint8_t B[3], uint8_t out[4]) {
    uint8_t cols[6] = {W[0], W[1], W[2], B[0], B[1], B[2]};
    uint8_t rows[4] = {0, 0, 0, 0};
    for (int bit = 0; bit < 4; bit++) {
        uint8_t m = 0;
        for (int c = 0; c < 6; c++) {
            if ((cols[c] >> bit) & 1) m |= (uint8_t)(1u << c);
        }
        rows[bit] = m;
    }
    int piv_col[4];
    int rank = 0;
    for (int c = 0; c < 6 && rank < 4; c++) {
        int found = -1;
        for (int r = rank; r < 4; r++) {
            if ((rows[r] >> c) & 1) { found = r; break; }
        }
        if (found < 0) continue;
        uint8_t tmp = rows[rank]; rows[rank] = rows[found]; rows[found] = tmp;
        for (int r = 0; r < 4; r++) {
            if (r != rank && ((rows[r] >> c) & 1)) rows[r] ^= rows[rank];
        }
        piv_col[rank++] = c;
    }
    int is_piv[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i < rank; i++) is_piv[piv_col[i]] = 1;
    int d = 0;
    for (int c = 0; c < 6; c++) {
        if (!is_piv[c]) {
            uint8_t vec = (uint8_t)(1u << c);
            for (int i = 0; i < rank; i++) {
                if ((rows[i] >> c) & 1) vec |= (uint8_t)(1u << piv_col[i]);
            }
            out[d++] = vec;
        }
    }
    return d;
}

static int exact_gf2_check(const uint8_t W[3], const uint8_t B2[3], const uint8_t B3[3], int deg2_mode) {
    uint64_t piv_m[56];
    uint8_t piv_r[56];
    uint8_t has_piv[56];
    memset(has_piv, 0, sizeof(has_piv));

    uint8_t wlut[8], b2lut[8], b3lut[8];
    for (int i = 0; i < 8; i++) {
        wlut[i] = (uint8_t)(((i & 1) ? W[0] : 0) ^ ((i & 2) ? W[1] : 0) ^ ((i & 4) ? W[2] : 0));
        b2lut[i] = (uint8_t)(((i & 1) ? B2[0] : 0) ^ ((i & 2) ? B2[1] : 0) ^ ((i & 4) ? B2[2] : 0));
        b3lut[i] = (uint8_t)(((i & 1) ? B3[0] : 0) ^ ((i & 2) ? B3[1] : 0) ^ ((i & 4) ? B3[2] : 0));
    }
    for (int r = 0; r < 8; r++) {
        uint8_t wr = wlut[r];
        for (int x = 0; x < 8; x++) {
            uint8_t s1 = wr ^ (uint8_t)x;
            uint8_t s2 = wr ^ b2lut[x];
            uint8_t s3 = wr ^ b3lut[x];
            uint64_t m = (1ULL << r) | (1ULL << (8 + s1)) | (1ULL << (24 + s2)) | (1ULL << (40 + s3));
            uint8_t rhs = deg2_mode ? (((x & 3) == 3) ? 1 : 0) : ((x == 7) ? 1 : 0);
            while (m) {
                int b = 63 - __builtin_clzll(m);
                if (has_piv[b]) {
                    m ^= piv_m[b];
                    rhs ^= piv_r[b];
                } else {
                    piv_m[b] = m;
                    piv_r[b] = rhs;
                    has_piv[b] = 1;
                    break;
                }
            }
            if (m == 0 && rhs == 1) return 0;
        }
    }
    return 1;
}

typedef struct { uint8_t c[3]; } Mat43;
typedef struct { uint8_t k[4]; int d; } Ker;

int main(int argc, char **argv) {
    int run_sanity_deg2 = 0;
    if (argc > 1 && strcmp(argv[1], "--sanity-deg2") == 0) {
        run_sanity_deg2 = 1;
    }

    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);

    Mat43 R3[2520];
    int nR3 = 0;
    for (int a = 1; a < 16; a++)
        for (int b = 1; b < 16; b++)
            for (int c = 1; c < 16; c++)
                if (is_rank3((uint8_t)a, (uint8_t)b, (uint8_t)c)) {
                    R3[nR3].c[0] = (uint8_t)a;
                    R3[nR3].c[1] = (uint8_t)b;
                    R3[nR3].c[2] = (uint8_t)c;
                    nR3++;
                }
    if (nR3 != 2520) {
        fprintf(stderr, "ERROR: expected 2520 rank-3 matrices, got %d\n", nR3);
        return 2;
    }

    uint8_t W_all[15][3];
    for (int alpha = 1; alpha < 16; alpha++) {
        uint8_t bas[3];
        int nb = 0;
        for (int v = 1; v < 16 && nb < 3; v++) {
            if (__builtin_parity(v & alpha)) continue;
            int ind = 1;
            if (nb == 1 && v == bas[0]) ind = 0;
            if (nb == 2 && (v == bas[0] || v == bas[1] || v == (bas[0] ^ bas[1]))) ind = 0;
            if (ind) bas[nb++] = (uint8_t)v;
        }
        W_all[alpha - 1][0] = bas[0];
        W_all[alpha - 1][1] = bas[1];
        W_all[alpha - 1][2] = bas[2];
    }

    uint8_t E[3] = {1, 2, 4};

    if (run_sanity_deg2) {
        /* Positive control: test x_0 & x_1 (deg 2) on W_0 = [1, 2, 4] across 500 valid triples */
        uint8_t W0[3] = {1, 2, 4};
        int checked = 0, hits = 0;
        for (int i = 0; i < 2520 && checked < 500; i += 17) {
            uint8_t B2[3] = {E[0] ^ R3[i].c[0], E[1] ^ R3[i].c[1], E[2] ^ R3[i].c[2]};
            for (int j = 0; j < 2520 && checked < 500; j += 131) {
                const uint8_t *B3 = R3[j].c;
                if (!is_rank3(B2[0] ^ B3[0], B2[1] ^ B3[1], B2[2] ^ B3[2])) continue;
                checked++;
                if (exact_gf2_check(W0, B2, B3, 1)) hits++;
            }
        }
        clock_gettime(CLOCK_MONOTONIC, &ts1);
        double dt = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
        printf("{\"mode\":\"sanity_deg2\",\"checked\":%d,\"hits\":%d,\"elapsed_s\":%.4f}\n",
               checked, hits, dt);
        return (hits > 0) ? 0 : 1;
    }

    uint64_t total_valid = 0;
    uint64_t filter_survivors = 0;
    uint64_t exact_hits = 0;

    static Ker K2_tab[2520];
    static Ker K3_tab[2520];

    for (int wi = 0; wi < 15; wi++) {
        uint8_t *W = W_all[wi];
        uint8_t K1[4];
        int d1 = compute_kernel(W, E, K1);

        for (int i = 0; i < 2520; i++) {
            uint8_t B2[3] = {E[0] ^ R3[i].c[0], E[1] ^ R3[i].c[1], E[2] ^ R3[i].c[2]};
            K2_tab[i].d = compute_kernel(W, B2, K2_tab[i].k);
            K3_tab[i].d = compute_kernel(W, R3[i].c, K3_tab[i].k);
        }

        for (int i = 0; i < 2520; i++) {
            uint8_t B2[3] = {E[0] ^ R3[i].c[0], E[1] ^ R3[i].c[1], E[2] ^ R3[i].c[2]};
            const Ker *k2 = &K2_tab[i];
            for (int j = 0; j < 2520; j++) {
                const uint8_t *B3 = R3[j].c;
                if (!is_rank3(B2[0] ^ B3[0], B2[1] ^ B3[1], B2[2] ^ B3[2])) continue;
                total_valid++;
                const Ker *k3 = &K3_tab[j];
                int ok0 = 1, ok1 = 1;
                for (int a = 0; a < d1 && (ok0 || ok1); a++) {
                    uint8_t r1 = K1[a] & 7, x1 = (K1[a] >> 3) & 7;
                    for (int b = 0; b < k2->d && (ok0 || ok1); b++) {
                        uint8_t r2 = k2->k[b] & 7, x2 = (k2->k[b] >> 3) & 7;
                        for (int c = 0; c < k3->d && (ok0 || ok1); c++) {
                            uint8_t r3 = k3->k[c] & 7, x3 = (k3->k[c] >> 3) & 7;
                            int dx = det3(x1, x2, x3);
                            int dr = det3(r1, r2, r3);
                            if (dx != 0) ok0 = 0;
                            if (dx != dr) ok1 = 0;
                        }
                    }
                }
                if (!ok0 && !ok1) continue;
                filter_survivors++;
                if (exact_gf2_check(W, B2, B3, 0)) {
                    exact_hits++;
                }
            }
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double dt = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
    printf("{\"mode\":\"and3_exhaustive\",\"subspaces\":15,\"rank3_mats\":2520,"
           "\"valid_quotient_classes\":%llu,\"derivative_filter_survivors\":%llu,"
           "\"exact_hits\":%llu,\"elapsed_s\":%.4f}\n",
           (unsigned long long)total_valid,
           (unsigned long long)filter_survivors,
           (unsigned long long)exact_hits,
           dt);
    return (exact_hits == 0) ? 0 : 1;
}
