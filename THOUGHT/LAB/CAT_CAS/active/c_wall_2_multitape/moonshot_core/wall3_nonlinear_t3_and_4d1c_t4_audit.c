/* wall3_nonlinear_t3_and_4d1c_t4_audit.c
 * Clean C99 joint restoration + AND_s nonlinear permutation solver for:
 *   - Positive control: s=3, k=1 (3d+1c+1o, S_16, t=4)
 *   - Frontier probe:   s=4, k=1 (4d+1c+1o, S_32, t=4) vs Theorem 1 affine floor t >= 5
 * Outputs compact JSON summary to stdout. Zero warnings under -O3 -Wall -Wextra -Werror.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return rng_state = x;
}

static int eval_restore(int s, const int *u0, const int *U1, const int *U2, const int *U3, int *v_out) {
    int R = 1 << s;
    int err = 0;
    uint32_t used_v = 0;
    for (int r = 0; r < R; r++) {
        int cnt[32] = {0};
        int ur = u0[r];
        int best_v = 0, best_c = 0;
        for (int x = 0; x < R; x++) {
            int s1 = ur ^ x;
            int s2 = U1[s1] ^ x;
            int s3 = U2[s2] ^ x;
            int s4 = U3[s3] ^ x;
            int c = ++cnt[s4];
            if (c > best_c) {
                best_c = c;
                best_v = s4;
            }
        }
        err += (R - best_c);
        v_out[r] = best_v;
        if (used_v & (1U << best_v)) {
            err += 4;
        }
        used_v |= (1U << best_v);
    }
    return err;
}

static int eval_target(int s, const int *u0, const int *U1, const int *U2, int mask_req, int *rank_out) {
    int R = 1 << s;
    int N = 1 << (s + 1);
    uint64_t piv_lo[128] = {0}, piv_hi[128] = {0};
    int piv_rhs[128] = {0};
    uint8_t has_piv[128] = {0};
    int rank = 0, contra = 0;

    for (int r = 0; r < R; r++) {
        int ur = u0[r];
        for (int x = 0; x < R; x++) {
            int s1 = ur ^ x;
            int s2 = U1[s1] ^ x;
            int s3 = U2[s2] ^ x;
            uint64_t lo = 0, hi = 0;
            int bs[4] = {r, R + s1, R + N + s2, R + 2 * N + s3};
            for (int i = 0; i < 4; i++) {
                if (bs[i] < 64) lo ^= (1ULL << bs[i]);
                else hi ^= (1ULL << (bs[i] - 64));
            }
            int rhs = ((x & mask_req) == mask_req) ? 1 : 0;
            while (lo || hi) {
                int p = hi ? (64 + 63 - __builtin_clzll(hi)) : (63 - __builtin_clzll(lo));
                if (has_piv[p]) {
                    lo ^= piv_lo[p];
                    hi ^= piv_hi[p];
                    rhs ^= piv_rhs[p];
                } else {
                    has_piv[p] = 1;
                    piv_lo[p] = lo;
                    piv_hi[p] = hi;
                    piv_rhs[p] = rhs;
                    rank++;
                    goto next_eq;
                }
            }
            if (rhs) contra++;
            next_eq:;
        }
    }
    if (rank_out) *rank_out = rank;
    return contra;
}

static inline int pack16(int z, int b3) { return (z & 7) | (b3 << 3) | ((z >> 3) << 4); }
static inline int unp_z(int st) { return (st & 7) | ((st >> 4) << 3); }
static inline int unp_b(int st) { return (st >> 3) & 1; }

static void run_s3_control(int restarts, int steps) {
    int u0[8], U1[16], U2[16], U3[16], v_out[8];
    int rest_found = 0, exact_hits = 0, best_contra = 9999, best_rank = 0;
    rng_state = 0x123456789abcdef1ULL;

    for (int rep = 0; rep < restarts; rep++) {
        if (rep & 1) {
            int um = (int)(xorshift64() % 7) + 1;
            for (int r = 0; r < 8; r++) u0[r] = r | (__builtin_parity(r & um) << 3);
        } else {
            int tp[16];
            for (int i = 0; i < 16; i++) tp[i] = i;
            for (int i = 15; i > 0; i--) {
                int j = (int)(xorshift64() % (uint64_t)(i + 1));
                int t = tp[i]; tp[i] = tp[j]; tp[j] = t;
            }
            for (int r = 0; r < 8; r++) u0[r] = tp[r];
        }
        for (int i = 0; i < 16; i++) U1[i] = U2[i] = U3[i] = i;
        for (int i = 15; i > 0; i--) {
            int j = (int)(xorshift64() % (uint64_t)(i + 1)); int t = U1[i]; U1[i] = U1[j]; U1[j] = t;
            j = (int)(xorshift64() % (uint64_t)(i + 1)); t = U2[i]; U2[i] = U2[j]; U2[j] = t;
            j = (int)(xorshift64() % (uint64_t)(i + 1)); t = U3[i]; U3[i] = U3[j]; U3[j] = t;
        }

        int cur_r = eval_restore(3, u0, U1, U2, U3, v_out);
        int cur_rk = 0;
        int cur_c = eval_target(3, u0, U1, U2, 7, &cur_rk);
        int cur_obj = cur_r * 6 + cur_c * 3;

        for (int st = 0; st < steps; st++) {
            if (cur_r == 0 && cur_c == 0) break;
            int w = (int)(xorshift64() % 10);
            int a = 0, b = 0, old_v = 0;
            int *P = NULL;
            if (w < 9) {
                P = (w < 3) ? U1 : (w < 6 ? U2 : U3);
                a = (int)(xorshift64() % 16);
                b = (int)(xorshift64() % 15);
                if (b >= a) b++;
                int t = P[a]; P[a] = P[b]; P[b] = t;
            } else {
                uint32_t used = 0;
                for (int r = 0; r < 8; r++) used |= (1U << u0[r]);
                int unused[8], nu = 0;
                for (int v = 0; v < 16; v++) if (!(used & (1U << v))) unused[nu++] = v;
                a = (int)(xorshift64() % 8);
                old_v = u0[a];
                u0[a] = unused[xorshift64() % (uint64_t)nu];
            }
            int nr = eval_restore(3, u0, U1, U2, U3, v_out);
            int nrk = cur_rk;
            int nc = (nr <= cur_r + 4) ? eval_target(3, u0, U1, U2, 7, &nrk) : cur_c + 10;
            int nobj = nr * 6 + nc * 3;
            int acc = (nobj <= cur_obj);
            if (!acc) {
                int diff = nobj - cur_obj;
                int sh = (st < steps / 3) ? 3 : ((st < 2 * steps / 3) ? 5 : 7);
                if (diff <= 6 && ((xorshift64() & ((1ULL << sh) - 1)) == 0)) acc = 1;
            }
            if (acc) {
                cur_r = nr; cur_c = nc; cur_rk = nrk; cur_obj = nobj;
            } else {
                if (P) { int t = P[a]; P[a] = P[b]; P[b] = t; }
                else { u0[a] = old_v; }
            }
        }
        if (cur_r == 0) {
            rest_found++;
            if (cur_c < best_contra) best_contra = cur_c;
            if (cur_rk > best_rank) best_rank = cur_rk;
            if (cur_c == 0) exact_hits++;
        }
    }
    printf("{\"s\":3,\"k\":1,\"t\":4,\"restarts\":%d,\"steps\":%d,\"restoring_found\":%d,\"exact_and_hits\":%d,\"best_contra\":%d,\"best_rank\":%d}\n",
           restarts, steps, rest_found, exact_hits, best_contra, best_rank);
}

static void run_s4_probe(int restarts, int steps) {
    const int u0_16[8] = {0, 1, 6, 7, 10, 11, 12, 13};
    const int U1_16[16] = {0, 3, 13, 8, 14, 11, 2, 1, 15, 10, 4, 7, 6, 5, 12, 9};
    const int U2_16[16] = {0, 2, 15, 13, 3, 1, 12, 14, 5, 9, 8, 4, 10, 6, 7, 11};
    const int U3_16[16] = {0, 15, 5, 11, 9, 6, 13, 3, 12, 2, 8, 7, 4, 10, 1, 14};

    int u0[16], U1[32], U2[32], U3[32], v_out[16];
    int rest_found = 0, deg3_hits = 0, exact_hits = 0, best_contra = 9999, best_rank = 0;
    rng_state = 0xfeedfacecafebeefULL;

    for (int rep = 0; rep < restarts; rep++) {
        if (rep < restarts / 2) {
            for (int r = 0; r < 16; r++) u0[r] = pack16(u0_16[r & 7], r >> 3);
            for (int s = 0; s < 32; s++) {
                U1[s] = pack16(U1_16[unp_z(s)], unp_b(s));
                U2[s] = pack16(U2_16[unp_z(s)], unp_b(s));
                U3[s] = pack16(U3_16[unp_z(s)], unp_b(s));
            }
            int kicks = 4 + (rep % 9);
            for (int k = 0; k < kicks; k++) {
                int w = (int)(xorshift64() % 3);
                int *P = (w == 0) ? U1 : (w == 1 ? U2 : U3);
                int a = (int)(xorshift64() % 32), b = (int)(xorshift64() % 32);
                int t = P[a]; P[a] = P[b]; P[b] = t;
            }
        } else {
            int um = (int)(xorshift64() % 15) + 1;
            for (int r = 0; r < 16; r++) u0[r] = r | (__builtin_parity(r & um) << 4);
            for (int i = 0; i < 32; i++) U1[i] = U2[i] = U3[i] = i;
            for (int i = 31; i > 0; i--) {
                int j = (int)(xorshift64() % (uint64_t)(i + 1)); int t = U1[i]; U1[i] = U1[j]; U1[j] = t;
                j = (int)(xorshift64() % (uint64_t)(i + 1)); t = U2[i]; U2[i] = U2[j]; U2[j] = t;
                j = (int)(xorshift64() % (uint64_t)(i + 1)); t = U3[i]; U3[i] = U3[j]; U3[j] = t;
            }
        }

        int cur_r = eval_restore(4, u0, U1, U2, U3, v_out);
        int cur_rk = 0;
        int cur_c = eval_target(4, u0, U1, U2, 15, &cur_rk);
        int cur_obj = cur_r * 5 + cur_c * 4;

        for (int st = 0; st < steps; st++) {
            if (cur_r == 0 && cur_c == 0) break;
            int w = (int)(xorshift64() % 10);
            int a = 0, b = 0, old_v = 0;
            int *P = NULL;
            if (w < 9) {
                P = (w < 3) ? U1 : (w < 6 ? U2 : U3);
                a = (int)(xorshift64() % 32);
                b = (int)(xorshift64() % 31);
                if (b >= a) b++;
                int t = P[a]; P[a] = P[b]; P[b] = t;
            } else {
                uint32_t used = 0;
                for (int r = 0; r < 16; r++) used |= (1U << u0[r]);
                int unused[16], nu = 0;
                for (int v = 0; v < 32; v++) if (!(used & (1U << v))) unused[nu++] = v;
                a = (int)(xorshift64() % 16);
                old_v = u0[a];
                u0[a] = unused[xorshift64() % (uint64_t)nu];
            }
            int nr = eval_restore(4, u0, U1, U2, U3, v_out);
            int nrk = cur_rk;
            int nc = (nr <= cur_r + 6) ? eval_target(4, u0, U1, U2, 15, &nrk) : cur_c + 12;
            int nobj = nr * 5 + nc * 4;
            int acc = (nobj <= cur_obj);
            if (!acc) {
                int diff = nobj - cur_obj;
                int sh = (st < steps / 3) ? 3 : ((st < 2 * steps / 3) ? 5 : 8);
                if (diff <= 8 && ((xorshift64() & ((1ULL << sh) - 1)) == 0)) acc = 1;
            }
            if (acc) {
                cur_r = nr; cur_c = nc; cur_rk = nrk; cur_obj = nobj;
            } else {
                if (P) { int t = P[a]; P[a] = P[b]; P[b] = t; }
                else { u0[a] = old_v; }
            }
        }
        if (cur_r == 0) {
            rest_found++;
            if (cur_c < best_contra) best_contra = cur_c;
            if (cur_rk > best_rank) best_rank = cur_rk;
            if (cur_c == 0) {
                exact_hits++;
            } else {
                int m3[4] = {7, 11, 13, 14};
                for (int mi = 0; mi < 4; mi++) {
                    if (eval_target(4, u0, U1, U2, m3[mi], NULL) == 0) {
                        deg3_hits++;
                        break;
                    }
                }
            }
        }
    }
    printf("{\"s\":4,\"k\":1,\"t\":4,\"restarts\":%d,\"steps\":%d,\"restoring_found\":%d,\"deg3_hits\":%d,\"exact_and_hits\":%d,\"best_contra\":%d,\"best_rank\":%d}\n",
           restarts, steps, rest_found, deg3_hits, exact_hits, best_contra, best_rank);
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--s3") == 0) {
        run_s3_control(120, 22000);
        return 0;
    }
    if (argc > 1 && strcmp(argv[1], "--s4") == 0) {
        run_s4_probe(160, 60000);
        return 0;
    }
    run_s3_control(120, 22000);
    run_s4_probe(160, 60000);
    return 0;
}
