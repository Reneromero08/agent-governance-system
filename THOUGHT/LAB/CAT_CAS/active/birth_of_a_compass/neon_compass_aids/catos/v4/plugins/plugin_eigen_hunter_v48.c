/*
 * plugin_eigen_hunter_v48.c - CatOS v4.8 Plugin #13:
 *   1. Single-Launch GPU-Resident 4-Shear SL(2d) Turbo Trainer (In-Register w0 + CE + Zero-Eq
 *      Prototype Centroid Pull + O(1)-RAM Algebraic Reverse + Continuous Group Polish for L=256..1024!)
 *   2. GPU-Resident Unrestricted Nonlinear S_16 Slice Permutation SA on OPEN S_32 (4d+1c, t=5, L=4)
 *      and S_32 (t=6, L=5), bit-exact identical to OpenMP CPU fallback!
 *   3. RTX 3060 PTX 4x3 Linear-Slice Hunter + Exact GL(4, F_2) Lift into 32/32-Bijective
 *      Degree-2 S_32 (4d+1c, t=6) AND_4 Witnesses (plus open t=5 4x3 slice sweep)!
 *
 * Pure 7-bit ASCII, zero nvcc, zero PyTorch CUDA dependency, zero AVX/AVX2/BMI1/BMI2.
 * Compile with:
 *   gcc -O3 -shared -fPIC -fopenmp -march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 -mno-fma \
 *       -ffp-contract=off -Wall -Wextra -Werror plugin_eigen_hunter_v48.c -o plugin_eigen_hunter_v48.so -ldl -lm
 */
#define _POSIX_C_SOURCE 200809L
#include "../include/catos_eigen_hunter_v48.h"

#include <dlfcn.h>
#include <math.h>
#include <omp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double _now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void _sleep_us(uint32_t us) {
    if (us == 0u) return;
    struct timespec req;
    req.tv_sec = (time_t)(us / 1000000u);
    req.tv_nsec = (long)(us % 1000000u) * 1000L;
    nanosleep(&req, NULL);
}

static inline uint64_t _sm64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline double _q16(double z) {
    return rint(z * 65536.0) * (1.0 / 65536.0);
}

/* =========================================================================
 * 1. GF(2) 4x4 Helpers & Exact GL(4) Lift into 32/32-Bijective S_32 (t=6)
 * ========================================================================= */

static inline uint32_t _par4(uint32_t x) {
    return (0x6996u >> (x & 15u)) & 1u;
}

static inline uint32_t _mv4_rows(const uint8_t M[4], uint32_t v) {
    uint32_t o = 0u;
    if (_par4(M[0] & v)) o |= 1u;
    if (_par4(M[1] & v)) o |= 2u;
    if (_par4(M[2] & v)) o |= 4u;
    if (_par4(M[3] & v)) o |= 8u;
    return o;
}

static int _is_gl4_rows(const uint8_t M[4]) {
    uint32_t a[4] = { M[0], M[1], M[2], M[3] };
    for (int col = 0; col < 4; ++col) {
        int piv = -1;
        for (int r = col; r < 4; ++r) {
            if ((a[r] >> col) & 1u) { piv = r; break; }
        }
        if (piv < 0) return 0;
        uint32_t t = a[col]; a[col] = a[piv]; a[piv] = t;
        for (int r = 0; r < 4; ++r) {
            if (r != col && ((a[r] >> col) & 1u)) a[r] ^= a[col];
        }
    }
    return 1;
}

static int _inv_gl4_rows(const uint8_t M[4], uint8_t inv_out[4]) {
    uint32_t a[4] = { M[0], M[1], M[2], M[3] };
    uint32_t inv[4] = { 1u, 2u, 4u, 8u };
    for (int col = 0; col < 4; ++col) {
        int piv = -1;
        for (int r = col; r < 4; ++r) {
            if ((a[r] >> col) & 1u) { piv = r; break; }
        }
        if (piv < 0) return 0;
        uint32_t t = a[col]; a[col] = a[piv]; a[piv] = t;
        t = inv[col]; inv[col] = inv[piv]; inv[piv] = t;
        for (int r = 0; r < 4; ++r) {
            if (r != col && ((a[r] >> col) & 1u)) {
                a[r] ^= a[col];
                inv[r] ^= inv[col];
            }
        }
    }
    for (int r = 0; r < 4; ++r) inv_out[r] = (uint8_t)(inv[r] & 15u);
    return 1;
}

static void _mul_gl4_rows(const uint8_t A[4], const uint8_t B[4], uint8_t C[4]) {
    for (int i = 0; i < 4; ++i) {
        uint8_t row = 0u;
        for (int k = 0; k < 4; ++k) {
            if ((A[i] >> k) & 1u) row ^= B[k];
        }
        C[i] = row;
    }
}

/* Exact 4x3 slice lift (L=5 -> t=6) to full GL(4) transitions + explicit 32/32 S_32 U_0..U_6! */
static int _try_lift_L5_and_build_s32(const uint8_t C_in[5][4], v48_s32_t6_witness_t *w_out) {
    static const uint8_t perms[24][4] = {
        {1,2,3,4},{1,2,4,3},{1,3,2,4},{1,3,4,2},{1,4,2,3},{1,4,3,2},
        {2,1,3,4},{2,1,4,3},{2,3,1,4},{2,3,4,1},{2,4,1,3},{2,4,3,1},
        {3,1,2,4},{3,1,4,2},{3,2,1,4},{3,2,4,1},{3,4,1,2},{3,4,2,1},
        {4,1,2,3},{4,1,3,2},{4,2,1,3},{4,2,3,1},{4,3,1,2},{4,3,2,1}
    };
    const uint8_t B0[4] = { 1u, 2u, 4u, 8u };
    uint8_t B[5][4];
    int found = 0;

    for (int pi = 0; pi < 24 && !found; ++pi) {
        const uint8_t *C1 = C_in[perms[pi][0]];
        const uint8_t *C2 = C_in[perms[pi][1]];
        const uint8_t *C3 = C_in[perms[pi][2]];
        const uint8_t *C4 = C_in[perms[pi][3]];
        for (int d4 = 0; d4 < 16 && !found; ++d4) {
            uint8_t B4[4];
            for (int r = 0; r < 4; ++r) B4[r] = (uint8_t)(C4[r] | (((d4 >> r) & 1) << 3));
            if (!_is_gl4_rows(B4)) continue;
            for (int d1 = 0; d1 < 16 && !found; ++d1) {
                uint8_t B1[4], D1[4];
                for (int r = 0; r < 4; ++r) {
                    B1[r] = (uint8_t)(C1[r] | (((d1 >> r) & 1) << 3));
                    D1[r] = (uint8_t)(B1[r] ^ B0[r]);
                }
                if (!_is_gl4_rows(D1)) continue;
                for (int d2 = 0; d2 < 16 && !found; ++d2) {
                    uint8_t B2[4], D2[4];
                    for (int r = 0; r < 4; ++r) {
                        B2[r] = (uint8_t)(C2[r] | (((d2 >> r) & 1) << 3));
                        D2[r] = (uint8_t)(B2[r] ^ B1[r]);
                    }
                    if (!_is_gl4_rows(D2)) continue;
                    for (int d3 = 0; d3 < 16 && !found; ++d3) {
                        uint8_t B3[4], D3[4], D4[4];
                        for (int r = 0; r < 4; ++r) {
                            B3[r] = (uint8_t)(C3[r] | (((d3 >> r) & 1) << 3));
                            D3[r] = (uint8_t)(B3[r] ^ B2[r]);
                            D4[r] = (uint8_t)(B4[r] ^ B3[r]);
                        }
                        if (_is_gl4_rows(D3) && _is_gl4_rows(D4)) {
                            for (int r = 0; r < 4; ++r) {
                                B[0][r] = B0[r]; B[1][r] = B1[r]; B[2][r] = B2[r];
                                B[3][r] = B3[r]; B[4][r] = B4[r];
                            }
                            found = 1;
                        }
                    }
                }
            }
        }
    }
    if (!found) return 0;

    /* Build explicit 32/32 bijective degree-2 gates U_0 .. U_6! */
    uint8_t D1[4], D2[4], D3[4], D4[4];
    for (int r = 0; r < 4; ++r) {
        D1[r] = (uint8_t)(B[1][r] ^ B[0][r]);
        D2[r] = (uint8_t)(B[2][r] ^ B[1][r]);
        D3[r] = (uint8_t)(B[3][r] ^ B[2][r]);
        D4[r] = (uint8_t)(B[4][r] ^ B[3][r]);
    }
    uint8_t H1[4], H2[4], H3[4], H4[4], B4inv[4];
    if (!_inv_gl4_rows(D1, H1) || !_inv_gl4_rows(D2, H2) ||
        !_inv_gl4_rows(D3, H3) || !_inv_gl4_rows(D4, H4) || !_inv_gl4_rows(B[4], B4inv)) {
        return 0;
    }
    uint8_t A2[4], A3[4], A4[4], A5[4];
    _mul_gl4_rows(H2, D1, A2);     /* H2 * H1^{-1} = H2 * D1 */
    _mul_gl4_rows(H3, D2, A3);     /* H3 * H2^{-1} = H3 * D2 */
    _mul_gl4_rows(H4, D3, A4);     /* H4 * H3^{-1} = H4 * D3 */
    _mul_gl4_rows(B4inv, D4, A5);  /* B4^{-1} * H4^{-1} = B4^{-1} * D4 */

    for (int j = 0; j < 5; ++j) {
        for (int r = 0; r < 4; ++r) w_out->B1s[j][r] = B[j][r];
    }

    for (uint32_t st = 0; st < 32u; ++st) {
        uint32_t r = st & 15u;
        uint32_t c = (st >> 4) & 1u;
        uint32_t r3 = (r >> 3) & 1u;

        /* U_0: (r, c) -> (r, c ^ r_3) */
        w_out->gates[0][st] = (uint8_t)(r | ((c ^ r3) << 4));

        /* U_1: c1 = c ^ r_3; r1 = c1 ? H1*r : r */
        uint32_t c1 = c ^ r3;
        uint32_t r1 = c1 ? _mv4_rows(H1, r) : r;
        w_out->gates[1][st] = (uint8_t)(r1 | (c1 << 4));

        /* U_2: r2 = c ? A2*r : B4inv*r */
        uint32_t r2 = c ? _mv4_rows(A2, r) : _mv4_rows(B4inv, r);
        w_out->gates[2][st] = (uint8_t)(r2 | (c << 4));

        /* U_3: r3v = c ? A3*r : r */
        uint32_t r3v = c ? _mv4_rows(A3, r) : r;
        w_out->gates[3][st] = (uint8_t)(r3v | (c << 4));

        /* U_4: r4v = c ? A4*r : r */
        uint32_t r4v = c ? _mv4_rows(A4, r) : r;
        w_out->gates[4][st] = (uint8_t)(r4v | (c << 4));

        /* U_5: r5v = c ? A5*r : r; c5 = c ^ ((r5v >> 3) & 1) */
        uint32_t r5v = c ? _mv4_rows(A5, r) : r;
        uint32_t c5 = c ^ ((r5v >> 3) & 1u);
        w_out->gates[5][st] = (uint8_t)(r5v | (c5 << 4));

        /* U_6: c6 = c ^ r_3; r6 = B4 * r */
        uint32_t c6 = c ^ r3;
        uint32_t r6 = _mv4_rows(B[4], r);
        w_out->gates[6][st] = (uint8_t)(r6 | (c6 << 4));
    }
    w_out->lifted_ok = 1u;
    return 1;
}

/* =========================================================================
 * 2. Exact CPU References: Nonlinear S_16 Slice SA & 4x3 Slice Hunter
 * ========================================================================= */

static uint32_t _cpu_eval_nl_restore(const uint8_t P[6][16], uint32_t L) {
    uint32_t err = 0u;
    uint32_t used = 0u;
    for (uint32_t r = 0; r < 16u; ++r) {
        uint8_t cnt[16] = {0};
        uint32_t best_v = 0u, best_c = 0u;
        for (uint32_t x = 8u; x < 16u; ++x) {
            uint32_t st = r ^ x;
            for (uint32_t q = 0; q < L; ++q) st = P[q][st] ^ x;
            uint32_t c = (uint32_t)(++cnt[st]);
            if (c > best_c) { best_c = c; best_v = st; }
        }
        err += (8u - best_c);
        if (used & (1u << best_v)) err += 4u;
        used |= (1u << best_v);
    }
    return err;
}

static uint32_t _cpu_eval_nl_and_contra(const uint8_t P[6][16], uint32_t L) {
    uint64_t p0[96] = {0}, p1[96] = {0};
    uint8_t prhs[96] = {0};
    uint32_t contra = 0u;
    for (uint32_t r = 0; r < 16u; ++r) {
        for (uint32_t x = 8u; x < 16u; ++x) {
            uint64_t w0 = 1ULL << r, w1 = 0ULL;
            uint32_t st = r ^ x;
            for (uint32_t q = 0; q < L; ++q) {
                uint32_t b = 16u * (q + 1u) + st;
                if (b < 64u) w0 ^= (1ULL << b);
                else w1 ^= (1ULL << (b - 64u));
                if (q + 1u < L) st = P[q][st] ^ x;
            }
            uint8_t rhs = (x == 15u) ? 1u : 0u;
            while (w0 | w1) {
                uint32_t col = w1 ? (64u + 63u - (uint32_t)__builtin_clzll(w1))
                                  : (63u - (uint32_t)__builtin_clzll(w0));
                if (p0[col] | p1[col]) {
                    w0 ^= p0[col]; w1 ^= p1[col]; rhs ^= prhs[col];
                } else {
                    p0[col] = w0; p1[col] = w1; prhs[col] = rhs;
                    rhs = 0u;
                    break;
                }
            }
            if (rhs) contra++;
        }
    }
    return contra;
}

static void _cpu_run_one_nl_sa_chain(
    uint32_t L,
    uint64_t base_seed,
    uint32_t cid,
    uint32_t sa_steps,
    uint32_t *out_best_r,
    uint32_t *out_best_c,
    uint64_t *out_acc,
    uint8_t best_P[6][16]
) {
    if (L > 6u) L = 6u;
    static const uint8_t Q4[4] = { 2u, 3u, 8u, 12u };
    uint64_t rng = _sm64(base_seed ^ ((uint64_t)(cid + 1u) * 0x9E3779B97F4A7C15ULL));
    uint8_t P[6][16];
    for (uint32_t q = 0; q < L && q < 6u; ++q) {
        for (uint32_t s = 0; s < 16u; ++s) {
            P[q][s] = (q >= 2u) ? (uint8_t)_mv4_rows(Q4, s) : (uint8_t)s;
        }
    }
    uint32_t kicks = 3u + (cid % 12u);
    for (uint32_t k = 0; k < kicks; ++k) {
        rng = _sm64(rng);
        uint32_t gq = (uint32_t)(rng % L);
        uint32_t a = (uint32_t)((rng >> 8) & 15u);
        uint32_t b = (uint32_t)((rng >> 12) & 15u);
        uint8_t tmp = P[gq][a]; P[gq][a] = P[gq][b]; P[gq][b] = tmp;
    }

    uint32_t cur_r = _cpu_eval_nl_restore(P, L);
    uint32_t cur_c = _cpu_eval_nl_and_contra(P, L);
    uint32_t cur_obj = cur_r * 6u + cur_c * 4u;

    uint32_t best_r = cur_r, best_c = cur_c, best_obj = cur_obj;
    if (best_P) memcpy(best_P, P, sizeof(P));

    uint64_t accepted = 0ULL;
    const uint32_t s1_cut = sa_steps / 3u;
    const uint32_t s2_cut = (2u * sa_steps) / 3u;

    for (uint32_t st = 0; st < sa_steps; ++st) {
        if (cur_r == 0u && cur_c == 0u) break;
        rng = _sm64(rng);
        uint32_t gq = (uint32_t)(rng % L);
        uint32_t a = (uint32_t)((rng >> 8) & 15u);
        uint32_t b = (uint32_t)(((rng >> 12) % 15u));
        if (b >= a) b++;

        uint8_t tmp = P[gq][a]; P[gq][a] = P[gq][b]; P[gq][b] = tmp;
        uint32_t nr = _cpu_eval_nl_restore(P, L);
        uint32_t nc = (nr <= cur_r + 6u) ? _cpu_eval_nl_and_contra(P, L) : (cur_c + 12u);
        uint32_t nobj = nr * 6u + nc * 4u;

        int acc = (nobj <= cur_obj);
        if (!acc) {
            uint32_t diff = nobj - cur_obj;
            uint32_t sh = (st < s1_cut) ? 3u : ((st < s2_cut) ? 5u : 8u);
            if (diff <= 16u) {
                rng = _sm64(rng);
                uint32_t thresh = (uint32_t)(256u >> ((diff + sh - 1u) / sh));
                if ((uint32_t)(rng & 255u) < thresh) acc = 1;
            }
        }
        if (acc) {
            cur_r = nr; cur_c = nc; cur_obj = nobj;
            accepted++;
            if (nobj < best_obj || (nr == 0u && best_r > 0u) || (nr == 0u && best_r == 0u && nc < best_c)) {
                best_r = nr; best_c = nc; best_obj = nobj;
                if (best_P) memcpy(best_P, P, sizeof(P));
            }
        } else {
            tmp = P[gq][a]; P[gq][a] = P[gq][b]; P[gq][b] = tmp;
        }
    }
    *out_best_r = best_r;
    *out_best_c = best_c;
    *out_acc = accepted;
}

int v48_cpu_wall3_nl_slice_sa(
    uint32_t t_calls,
    uint64_t base_seed,
    uint32_t n_chains,
    uint32_t sa_steps,
    uint32_t max_hits,
    int n_threads,
    v48_wall3_hit_t *hits_out,
    v48_sa_summary_t *summary_out
) {
    if (t_calls < 5u || t_calls > 6u || n_chains == 0u) return -2;
    if (n_threads < 1) n_threads = 1;
    const uint32_t L = t_calls - 1u;

    double t0 = _now_ms();
    uint64_t tot_acc = 0ULL, zero_hits = 0ULL;
    uint32_t best_r_all = 0xFFFFFFFFu, best_c_all = 0xFFFFFFFFu, stored = 0u;

    #pragma omp parallel num_threads(n_threads)
    {
        uint64_t l_acc = 0ULL, l_zero = 0ULL;
        uint32_t l_br = 0xFFFFFFFFu, l_bc = 0xFFFFFFFFu;

        #pragma omp for schedule(static)
        for (uint32_t cid = 0; cid < n_chains; ++cid) {
            uint32_t br = 0u, bc = 0u;
            uint64_t acc = 0ULL;
            uint8_t best_P[6][16];
            _cpu_run_one_nl_sa_chain(L, base_seed, cid, sa_steps, &br, &bc, &acc, best_P);
            l_acc += acc;
            if (br < l_br || (br == l_br && bc < l_bc)) { l_br = br; l_bc = bc; }
            if (br == 0u && bc == 0u) l_zero++;
            if (hits_out && max_hits > 0u && br == 0u) {
                #pragma omp critical
                {
                    if (stored < max_hits) {
                        v48_wall3_hit_t *h = &hits_out[stored++];
                        memset(h, 0, sizeof(*h));
                        h->seed = base_seed;
                        h->chain_id = cid;
                        h->s_bits = 4u;
                        h->t_calls = t_calls;
                        h->restore_errors = br;
                        h->and_contra = bc;
                        h->gate_count = L;
                        for (uint32_t q = 0; q < L; ++q) memcpy(h->gates[q], best_P[q], 16u);
                    }
                }
            }
        }

        #pragma omp critical
        {
            tot_acc += l_acc;
            zero_hits += l_zero;
            if (l_br < best_r_all || (l_br == best_r_all && l_bc < best_c_all)) {
                best_r_all = l_br; best_c_all = l_bc;
            }
        }
    }

    if (summary_out) {
        summary_out->total_evals = (uint64_t)n_chains * (uint64_t)(sa_steps + 1u);
        summary_out->total_accepted = tot_acc;
        summary_out->zero_contra_hits = zero_hits;
        summary_out->n_chains = n_chains;
        summary_out->sa_steps = sa_steps;
        summary_out->best_restore_err = best_r_all;
        summary_out->best_and_contra = best_c_all;
        summary_out->num_hits_stored = stored;
        summary_out->kernel_ms = _now_ms() - t0;
        summary_out->used_gpu = 0;
    }
    return 0;
}

static void _gen_4x3_slice(uint32_t L, uint64_t base_seed, uint32_t tid, uint8_t C[5][4]) {
    C[0][0] = 1u; C[0][1] = 2u; C[0][2] = 4u; C[0][3] = 0u;
    uint64_t rng = _sm64(base_seed ^ ((uint64_t)(tid + 1u) * 0x9E3779B97F4A7C15ULL));
    for (uint32_t j = 1u; j < L; ++j) {
        rng = _sm64(rng);
        for (uint32_t r = 0; r < 4u; ++r) {
            uint32_t v = (uint32_t)((rng >> (8u * r)) & 31u);
            if (L == 4u && (tid & 1u)) {
                C[j][r] = ((v & 3u) == 0u) ? 0u : (uint8_t)((v >> 2) & 7u);
            } else {
                C[j][r] = (uint8_t)(v & 7u);
            }
        }
    }
}

static uint32_t _cpu_eval_4x3_slice(uint32_t L, const uint8_t C[5][4]) {
    uint64_t p0[96] = {0}, p1[96] = {0};
    uint8_t prhs[96] = {0};
    uint32_t contra = 0u;
    for (uint32_t r = 0; r < 16u; ++r) {
        for (uint32_t x = 0; x < 8u; ++x) {
            uint64_t w0 = 1ULL << r, w1 = 0ULL;
            for (uint32_t j = 0; j < L; ++j) {
                uint32_t sh = _mv4_rows(C[j], x);
                uint32_t b = 16u * (j + 1u) + (r ^ sh);
                if (b < 64u) w0 ^= (1ULL << b);
                else w1 ^= (1ULL << (b - 64u));
            }
            uint8_t rhs = (x == 7u) ? 1u : 0u;
            while (w0 | w1) {
                uint32_t col = w1 ? (64u + 63u - (uint32_t)__builtin_clzll(w1))
                                  : (63u - (uint32_t)__builtin_clzll(w0));
                if (p0[col] | p1[col]) {
                    w0 ^= p0[col]; w1 ^= p1[col]; rhs ^= prhs[col];
                } else {
                    p0[col] = w0; p1[col] = w1; prhs[col] = rhs;
                    rhs = 0u;
                    break;
                }
            }
            if (rhs) contra++;
        }
    }
    return contra;
}

int v48_cpu_wall3_s32_slice_lift(
    uint32_t t_calls,
    uint64_t base_seed,
    uint32_t n_slices,
    uint32_t max_witnesses,
    int n_threads,
    v48_s32_t6_witness_t *witnesses_out,
    v48_slice_summary_t *summary_out
) {
    if (t_calls < 5u || t_calls > 6u || n_slices == 0u) return -2;
    if (n_threads < 1) n_threads = 1;
    const uint32_t L = t_calls - 1u;

    double t0 = _now_ms();
    uint64_t zero_cnt = 0ULL;
    uint32_t min_c = 0xFFFFFFFFu;
    uint32_t zero_tids[512];
    uint32_t n_tids = 0u;

    #pragma omp parallel num_threads(n_threads)
    {
        uint64_t l_z = 0ULL;
        uint32_t l_min = 0xFFFFFFFFu;
        #pragma omp for schedule(static)
        for (uint32_t tid = 0; tid < n_slices; ++tid) {
            uint8_t C[5][4];
            _gen_4x3_slice(L, base_seed, tid, C);
            uint32_t c = _cpu_eval_4x3_slice(L, C);
            if (c < l_min) l_min = c;
            if (c == 0u) {
                l_z++;
                #pragma omp critical
                {
                    if (n_tids < 512u) zero_tids[n_tids++] = tid;
                }
            }
        }
        #pragma omp critical
        {
            zero_cnt += l_z;
            if (l_min < min_c) min_c = l_min;
        }
    }
    double kms = _now_ms() - t0;

    double tl0 = _now_ms();
    uint32_t lifted = 0u;
    if (t_calls == 6u && witnesses_out && max_witnesses > 0u) {
        for (uint32_t i = 0; i < n_tids && lifted < max_witnesses; ++i) {
            uint8_t C[5][4];
            _gen_4x3_slice(5u, base_seed, zero_tids[i], C);
            v48_s32_t6_witness_t w;
            memset(&w, 0, sizeof(w));
            w.tid = zero_tids[i];
            if (_try_lift_L5_and_build_s32(C, &w)) {
                witnesses_out[lifted++] = w;
            }
        }
    }
    double lms = _now_ms() - tl0;

    if (summary_out) {
        summary_out->total_slices = (uint64_t)n_slices;
        summary_out->zero_contra_slices = zero_cnt;
        summary_out->lifted_witnesses = lifted;
        summary_out->min_contra = min_c;
        summary_out->kernel_ms = kms;
        summary_out->lift_ms = lms;
        summary_out->used_gpu = 0;
    }
    return 0;
}

/* =========================================================================
 * 3. Native CUDA Driver API (libcuda.so.1) + Inline PTX 7.0 Kernels (Zero nvcc!)
 * ========================================================================= */

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef uint64_t CUdeviceptr;

typedef CUresult (*fn_cuInit)(unsigned int);
typedef CUresult (*fn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*fn_cuCtxCreate)(CUcontext *, unsigned int, CUdevice);
typedef CUresult (*fn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*fn_cuCtxSynchronize)(void);
typedef CUresult (*fn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*fn_cuModuleGetFunction)(CUfunction *, CUmodule, const char *);
typedef CUresult (*fn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*fn_cuMemFree)(CUdeviceptr);
typedef CUresult (*fn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (*fn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*fn_cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*fn_cuLaunchKernel)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int, unsigned int,
    void *, void **, void **
);

static const char *V48_PTX_SRC =
".version 7.0\n"
".target sm_60\n"
".address_size 64\n"
"\n"
"/* --- SplitMix64 --- */\n"
".func (.reg .u64 out_x) _v48_sm64(.reg .u64 in_x) {\n"
"    .reg .u64 %rd0, %rd1;\n"
"    add.u64 %rd0, in_x, 0x9E3779B97F4A7C15;\n"
"    shr.u64 %rd1, %rd0, 30; xor.b64 %rd0, %rd0, %rd1;\n"
"    mul.lo.u64 %rd0, %rd0, 0xBF58476D1CE4E5B9;\n"
"    shr.u64 %rd1, %rd0, 27; xor.b64 %rd0, %rd0, %rd1;\n"
"    mul.lo.u64 %rd0, %rd0, 0x94D049BB133111EB;\n"
"    shr.u64 %rd1, %rd0, 31; xor.b64 out_x, %rd0, %rd1;\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Exact Q16 Shear (zero FMA) --- */\n"
".func _v48_shear(.reg .u64 p_src, .reg .u64 p_dst, .reg .u64 p_mat, .reg .u32 dh, .reg .u32 sub_f) {\n"
"    .reg .u32 %ri, %rj, %ridx;\n"
"    .reg .u64 %rdo, %rdp;\n"
"    .reg .f64 %facc, %fs, %fm, %fp, %fq, %fd;\n"
"    .reg .pred %p0, %p1, %ps;\n"
"    setp.ne.u32 %ps, sub_f, 0;\n"
"    mov.u32 %rj, 0;\n"
"VSH_J:\n"
"    setp.ge.u32 %p0, %rj, dh; @%p0 bra VSH_D;\n"
"    mov.f64 %facc, 0d0000000000000000;\n"
"    mov.u32 %ri, 0;\n"
"VSH_I:\n"
"    setp.ge.u32 %p1, %ri, dh; @%p1 bra VSH_U;\n"
"    cvt.u64.u32 %rdo, %ri; shl.b64 %rdo, %rdo, 3; add.u64 %rdp, p_src, %rdo; ld.f64 %fs, [%rdp];\n"
"    mad.lo.u32 %ridx, %ri, dh, %rj; cvt.u64.u32 %rdo, %ridx; shl.b64 %rdo, %rdo, 3;\n"
"    add.u64 %rdp, p_mat, %rdo; ld.global.f64 %fm, [%rdp];\n"
"    mul.rn.f64 %fp, %fs, %fm; add.rn.f64 %facc, %facc, %fp;\n"
"    add.u32 %ri, %ri, 1; bra VSH_I;\n"
"VSH_U:\n"
"    mul.rn.f64 %fq, %facc, 0d40f0000000000000;\n"
"    cvt.rni.f64.f64 %fq, %fq;\n"
"    mul.rn.f64 %fq, %fq, 0d3ef0000000000000;\n"
"    cvt.u64.u32 %rdo, %rj; shl.b64 %rdo, %rdo, 3; add.u64 %rdp, p_dst, %rdo; ld.f64 %fd, [%rdp];\n"
"    @%ps bra VSH_SUB;\n"
"    add.rn.f64 %fd, %fd, %fq; bra VSH_ST;\n"
"VSH_SUB:\n"
"    sub.rn.f64 %fd, %fd, %fq;\n"
"VSH_ST:\n"
"    st.f64 [%rdp], %fd; add.u32 %rj, %rj, 1; bra VSH_J;\n"
"VSH_D:\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Exact Reverse Shear + STE Grad Accum (sm_60 red.global.add.f64) --- */\n"
".func _v48_rev_grad(.reg .u64 ps, .reg .u64 pd, .reg .u64 pgs, .reg .u64 pgd, .reg .u64 pm, .reg .u64 pgm, .reg .u32 dh) {\n"
"    .reg .u32 %ri, %rj, %ridx;\n"
"    .reg .u64 %rdo, %rdp;\n"
"    .reg .f64 %fs, %fgj, %fm, %fp, %facc, %fgs;\n"
"    .reg .pred %p0, %p1;\n"
"    call _v48_shear, (ps, pd, pm, dh, 1);\n"
"    mov.u32 %ri, 0;\n"
"VRG_I:\n"
"    setp.ge.u32 %p0, %ri, dh; @%p0 bra VRG_D;\n"
"    cvt.u64.u32 %rdo, %ri; shl.b64 %rdo, %rdo, 3; add.u64 %rdp, ps, %rdo; ld.f64 %fs, [%rdp];\n"
"    mov.f64 %facc, 0d0000000000000000;\n"
"    mov.u32 %rj, 0;\n"
"VRG_J:\n"
"    setp.ge.u32 %p1, %rj, dh; @%p1 bra VRG_U;\n"
"    cvt.u64.u32 %rdo, %rj; shl.b64 %rdo, %rdo, 3; add.u64 %rdp, pgd, %rdo; ld.f64 %fgj, [%rdp];\n"
"    mad.lo.u32 %ridx, %ri, dh, %rj; cvt.u64.u32 %rdo, %ridx; shl.b64 %rdo, %rdo, 3;\n"
"    add.u64 %rdp, pgm, %rdo; mul.rn.f64 %fp, %fs, %fgj; red.global.add.f64 [%rdp], %fp;\n"
"    add.u64 %rdp, pm, %rdo; ld.global.f64 %fm, [%rdp]; mul.rn.f64 %fp, %fm, %fgj; add.rn.f64 %facc, %facc, %fp;\n"
"    add.u32 %rj, %rj, 1; bra VRG_J;\n"
"VRG_U:\n"
"    cvt.u64.u32 %rdo, %ri; shl.b64 %rdo, %rdo, 3; add.u64 %rdp, pgs, %rdo; ld.f64 %fgs, [%rdp];\n"
"    add.rn.f64 %fgs, %fgs, %facc; st.f64 [%rdp], %fgs; add.u32 %ri, %ri, 1; bra VRG_I;\n"
"VRG_D:\n"
"    ret;\n"
"}\n"
"\n"
"/* === Kernel 13A: SINGLE-LAUNCH GPU-Resident Fused Epoch (w0 gen + Fwd + CE + Proto + O(1) Rev Backprop) === */\n"
".visible .entry v48_ptx_sl4_fused_ce_o1_step(\n"
"    .param .u64 p_m1, .param .u64 p_m2, .param .u64 p_m3, .param .u64 p_m4,\n"
"    .param .u64 p_eq, .param .u64 p_wh, .param .u64 p_bh,\n"
"    .param .u64 p_words, .param .u64 p_tgts, .param .u64 p_cids,\n"
"    .param .u64 p_protos, .param .u64 p_gprotos,\n"
"    .param .u64 p_gm1, .param .u64 p_gm2, .param .u64 p_gm3, .param .u64 p_gm4,\n"
"    .param .u64 p_ge, .param .u64 p_gw, .param .u64 p_gb, .param .u64 p_loss_err,\n"
"    .param .u32 p_nbatch, .param .u32 p_seqlen, .param .u32 p_ntok, .param .u32 p_dh,\n"
"    .param .u32 p_nslots, .param .u32 p_ncls,\n"
"    .param .f64 p_proto_w, .param .f64 p_tape_std, .param .u64 p_ep_seed\n"
") {\n"
"    .local .align 8 .b8 lw0[256];\n"
"    .local .align 8 .b8 la[128];\n"
"    .local .align 8 .b8 lb[128];\n"
"    .local .align 8 .b8 lw1e[256];\n"
"    .local .align 8 .b8 ldel[256];\n"
"    .local .align 8 .b8 ldd[256];\n"
"    .local .align 8 .b8 lga[128];\n"
"    .local .align 8 .b8 lgb[128];\n"
"    .local .align 8 .b8 llog[128];\n"
"    .reg .u32 %r<28>;\n"
"    .reg .u64 %rd<40>;\n"
"    .reg .f32 %f<6>;\n"
"    .reg .f64 %fd<16>;\n"
"    .reg .pred %p<12>;\n"
"\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2;\n" /* idx */
"    ld.param.u32 %r4, [p_nbatch];\n"
"    setp.ge.u32 %p0, %r3, %r4; @%p0 bra FCE_DONE;\n"
"\n"
"    ld.param.u64 %rd0, [p_m1]; ld.param.u64 %rd1, [p_m2]; ld.param.u64 %rd2, [p_m3]; ld.param.u64 %rd3, [p_m4];\n"
"    ld.param.u64 %rd4, [p_eq]; ld.param.u64 %rd5, [p_wh]; ld.param.u64 %rd6, [p_bh];\n"
"    ld.param.u64 %rd7, [p_words]; ld.param.u64 %rd8, [p_tgts]; ld.param.u64 %rd9, [p_cids];\n"
"    ld.param.u64 %rd10, [p_protos]; ld.param.u64 %rd11, [p_gprotos];\n"
"    ld.param.u64 %rd12, [p_gm1]; ld.param.u64 %rd13, [p_gm2]; ld.param.u64 %rd14, [p_gm3]; ld.param.u64 %rd15, [p_gm4];\n"
"    ld.param.u64 %rd16, [p_ge]; ld.param.u64 %rd17, [p_gw]; ld.param.u64 %rd18, [p_gb]; ld.param.u64 %rd19, [p_loss_err];\n"
"    ld.param.u32 %r5, [p_seqlen]; ld.param.u32 %r6, [p_ntok]; ld.param.u32 %r7, [p_dh];\n"
"    ld.param.u32 %r8, [p_nslots]; ld.param.u32 %r9, [p_ncls];\n"
"    ld.param.f64 %fd10, [p_proto_w]; ld.param.f64 %fd11, [p_tape_std]; ld.param.u64 %rd20, [p_ep_seed];\n"
"\n"
"    shl.b32 %r10, %r7, 1;\n"       /* d_tot = 2*dh */
"    mul.lo.u32 %r11, %r7, %r7;\n"  /* mat_sz = dh*dh */
"    cvta.local.u64 %rd21, lw0;\n"
"    cvta.local.u64 %rd22, la;\n"
"    cvta.local.u64 %rd23, lb;\n"
"    cvta.local.u64 %rd24, lw1e;\n"
"    cvta.local.u64 %rd25, ldel;\n"
"    cvta.local.u64 %rd26, ldd;\n"
"    cvta.local.u64 %rd27, lga;\n"
"    cvta.local.u64 %rd28, lgb;\n"
"    cvta.local.u64 %rd29, llog;\n"
"\n"
"    mul.wide.u32 %rd30, %r3, %r5; shl.b64 %rd30, %rd30, 2; add.u64 %rd30, %rd7, %rd30;\n" /* w_seq */
"\n"
"    /* 1. Generate Q16 CLT Gaussian w0[0..d_tot-1] in-register via SplitMix64 (zero HtoD!) */\n"
"    add.u32 %r12, %r3, 1; cvt.u64.u32 %rd31, %r12; mul.lo.u64 %rd31, %rd31, 0x9E3779B97F4A7C15;\n"
"    xor.b64 %rd31, %rd20, %rd31;\n"
"    mov.u32 %r13, 0;\n"
"FCE_GENW:\n"
"    setp.ge.u32 %p1, %r13, %r10; @%p1 bra FCE_P1F;\n"
"    call (%rd31), _v48_sm64, (%rd31);\n"
"    /* 4 x 16-bit uniforms -> CLT approx N(0, 1): scale = sqrt(3)/32768 * tape_std */\n"
"    cvt.u32.u64 %r14, %rd31; and.b32 %r15, %r14, 65535;\n"
"    shr.u32 %r16, %r14, 16; add.u32 %r15, %r15, %r16;\n"
"    shr.u64 %rd32, %rd31, 32; cvt.u32.u64 %r14, %rd32;\n"
"    and.b32 %r16, %r14, 65535; add.u32 %r15, %r15, %r16;\n"
"    shr.u32 %r16, %r14, 16; add.u32 %r15, %r15, %r16;\n"
"    sub.s32 %r15, %r15, 131070;\n"
"    cvt.rn.f64.s32 %fd0, %r15;\n"
"    mul.rn.f64 %fd0, %fd0, 0d3ef5000000000000;\n" /* ~2.0e-5 -> std ~ 1.0 */
"    mul.rn.f64 %fd0, %fd0, %fd11;\n"
"    mul.rn.f64 %fd0, %fd0, 0d40f0000000000000; cvt.rni.f64.f64 %fd0, %fd0; mul.rn.f64 %fd0, %fd0, 0d3ef0000000000000;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 3;\n"
"    add.u64 %rd34, %rd21, %rd33; st.f64 [%rd34], %fd0;\n"
"    /* Zero ldd[r13] */\n"
"    add.u64 %rd34, %rd26, %rd33; st.f64 [%rd34], 0d0000000000000000;\n"
"    add.u32 %r13, %r13, 1; bra FCE_GENW;\n"
"\n"
"    /* 2. Pass 1 forward: w1 = w0 + e_q */\n"
"FCE_P1F:\n"
"    mov.u32 %r13, 0;\n"
"FCE_LD1:\n"
"    setp.ge.u32 %p1, %r13, %r7; @%p1 bra FCE_P1FL;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 3;\n"
"    add.u64 %rd34, %rd21, %rd33; ld.f64 %fd0, [%rd34];\n"
"    add.u64 %rd35, %rd4, %rd33; ld.global.f64 %fd1, [%rd35];\n"
"    add.rn.f64 %fd0, %fd0, %fd1; add.u64 %rd34, %rd22, %rd33; st.f64 [%rd34], %fd0;\n"
"    add.u32 %r14, %r13, %r7; cvt.u64.u32 %rd36, %r14; shl.b64 %rd36, %rd36, 3;\n"
"    add.u64 %rd34, %rd21, %rd36; ld.f64 %fd2, [%rd34];\n"
"    add.u64 %rd35, %rd4, %rd36; ld.global.f64 %fd3, [%rd35];\n"
"    add.rn.f64 %fd2, %fd2, %fd3; add.u64 %rd34, %rd23, %rd33; st.f64 [%rd34], %fd2;\n"
"    add.u32 %r13, %r13, 1; bra FCE_LD1;\n"
"\n"
"FCE_P1FL:\n"
"    mov.u32 %r13, 0;\n"
"FCE_P1L:\n"
"    setp.ge.u32 %p1, %r13, %r5; @%p1 bra FCE_SV1;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 2; add.u64 %rd34, %rd30, %rd33; ld.global.u32 %r14, [%rd34];\n"
"    setp.ge.u32 %p2, %r14, %r6; @%p2 bra FCE_P1N;\n"
"    mul.wide.u32 %rd35, %r14, %r11; shl.b64 %rd35, %rd35, 3;\n"
"    add.u64 %rd36, %rd0, %rd35; call _v48_shear, (%rd22, %rd23, %rd36, %r7, 0);\n"
"    add.u64 %rd36, %rd1, %rd35; call _v48_shear, (%rd23, %rd22, %rd36, %r7, 0);\n"
"    add.u64 %rd36, %rd2, %rd35; call _v48_shear, (%rd22, %rd23, %rd36, %r7, 0);\n"
"    add.u64 %rd36, %rd3, %rd35; call _v48_shear, (%rd23, %rd22, %rd36, %r7, 0);\n"
"FCE_P1N:\n"
"    add.u32 %r13, %r13, 1; bra FCE_P1L;\n"
"\n"
"FCE_SV1:\n"
"    mov.u32 %r13, 0;\n"
"FCE_SV1L:\n"
"    setp.ge.u32 %p1, %r13, %r7; @%p1 bra FCE_P2FL;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 3;\n"
"    add.u64 %rd34, %rd22, %rd33; ld.f64 %fd0, [%rd34]; add.u64 %rd35, %rd24, %rd33; st.f64 [%rd35], %fd0;\n"
"    add.u32 %r14, %r13, %r7; cvt.u64.u32 %rd36, %r14; shl.b64 %rd36, %rd36, 3;\n"
"    add.u64 %rd34, %rd23, %rd33; ld.f64 %fd1, [%rd34]; add.u64 %rd35, %rd24, %rd36; st.f64 [%rd35], %fd1;\n"
"    /* Load w2 = w0 into la, lb */\n"
"    add.u64 %rd34, %rd21, %rd33; ld.f64 %fd2, [%rd34]; add.u64 %rd35, %rd22, %rd33; st.f64 [%rd35], %fd2;\n"
"    add.u64 %rd34, %rd21, %rd36; ld.f64 %fd3, [%rd34]; add.u64 %rd35, %rd23, %rd33; st.f64 [%rd35], %fd3;\n"
"    add.u32 %r13, %r13, 1; bra FCE_SV1L;\n"
"\n"
"    /* 3. Pass 2 forward: w2 = w0 */\n"
"FCE_P2FL:\n"
"    mov.u32 %r13, 0;\n"
"FCE_P2L:\n"
"    setp.ge.u32 %p1, %r13, %r5; @%p1 bra FCE_DEL;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 2; add.u64 %rd34, %rd30, %rd33; ld.global.u32 %r14, [%rd34];\n"
"    setp.ge.u32 %p2, %r14, %r6; @%p2 bra FCE_P2N;\n"
"    mul.wide.u32 %rd35, %r14, %r11; shl.b64 %rd35, %rd35, 3;\n"
"    add.u64 %rd36, %rd0, %rd35; call _v48_shear, (%rd22, %rd23, %rd36, %r7, 0);\n"
"    add.u64 %rd36, %rd1, %rd35; call _v48_shear, (%rd23, %rd22, %rd36, %r7, 0);\n"
"    add.u64 %rd36, %rd2, %rd35; call _v48_shear, (%rd22, %rd23, %rd36, %r7, 0);\n"
"    add.u64 %rd36, %rd3, %rd35; call _v48_shear, (%rd23, %rd22, %rd36, %r7, 0);\n"
"FCE_P2N:\n"
"    add.u32 %r13, %r13, 1; bra FCE_P2L;\n"
"\n"
"    /* Compute delta = w1e - w2e in ldel */\n"
"FCE_DEL:\n"
"    mov.u32 %r13, 0;\n"
"FCE_DELL:\n"
"    setp.ge.u32 %p1, %r13, %r7; @%p1 bra FCE_HEAD;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 3;\n"
"    add.u64 %rd34, %rd24, %rd33; ld.f64 %fd0, [%rd34];\n"
"    add.u64 %rd35, %rd22, %rd33; ld.f64 %fd1, [%rd35];\n"
"    sub.rn.f64 %fd0, %fd0, %fd1; add.u64 %rd34, %rd25, %rd33; st.f64 [%rd34], %fd0;\n"
"    add.u32 %r14, %r13, %r7; cvt.u64.u32 %rd36, %r14; shl.b64 %rd36, %rd36, 3;\n"
"    add.u64 %rd34, %rd24, %rd36; ld.f64 %fd2, [%rd34];\n"
"    add.u64 %rd35, %rd23, %rd33; ld.f64 %fd3, [%rd35];\n"
"    sub.rn.f64 %fd2, %fd2, %fd3; add.u64 %rd34, %rd25, %rd36; st.f64 [%rd34], %fd2;\n"
"    add.u32 %r13, %r13, 1; bra FCE_DELL;\n"
"\n"
"    /* 4. Multi-slot softmax CE + gw, gb + d_delta directly on GPU! */\n"
"FCE_HEAD:\n"
"    mul.lo.u32 %r15, %r4, %r8; cvt.rn.f64.u32 %fd12, %r15; rcp.rn.f64 %fd12, %fd12;\n" /* inv_ns */
"    mov.f64 %fd13, 0d0000000000000000;\n" /* sample ce_loss */
"    mov.u32 %r16, 0;\n" /* sl = 0..n_slots-1 */
"FCE_SL:\n"
"    setp.ge.u32 %p1, %r16, %r8; @%p1 bra FCE_PROTO;\n"
"    mul.lo.u32 %r17, %r16, %r9;\n" /* base_o = sl * n_classes */
"    mov.f64 %fd14, 0dc3e0000000000000;\n" /* mx = -1e19 */
"    mov.u32 %r18, 0;\n" /* c = 0..n_classes-1 */
"FCE_CL1:\n"
"    setp.ge.u32 %p2, %r18, %r9; @%p2 bra FCE_EXP;\n"
"    add.u32 %r19, %r17, %r18;\n"
"    cvt.u64.u32 %rd33, %r19; shl.b64 %rd33, %rd33, 3; add.u64 %rd34, %rd6, %rd33; ld.global.f64 %fd0, [%rd34];\n"
"    mul.wide.u32 %rd35, %r19, %r10; shl.b64 %rd35, %rd35, 3; add.u64 %rd35, %rd5, %rd35;\n"
"    mov.u32 %r20, 0;\n"
"FCE_DOT:\n"
"    setp.ge.u32 %p3, %r20, %r10; @%p3 bra FCE_DOTD;\n"
"    cvt.u64.u32 %rd36, %r20; shl.b64 %rd36, %rd36, 3;\n"
"    add.u64 %rd37, %rd35, %rd36; ld.global.f64 %fd1, [%rd37];\n"
"    add.u64 %rd37, %rd25, %rd36; ld.f64 %fd2, [%rd37];\n"
"    mul.rn.f64 %fd1, %fd1, %fd2; add.rn.f64 %fd0, %fd0, %fd1;\n"
"    add.u32 %r20, %r20, 1; bra FCE_DOT;\n"
"FCE_DOTD:\n"
"    cvt.u64.u32 %rd36, %r18; shl.b64 %rd36, %rd36, 3; add.u64 %rd37, %rd29, %rd36; st.f64 [%rd37], %fd0;\n"
"    max.f64 %fd14, %fd14, %fd0;\n"
"    add.u32 %r18, %r18, 1; bra FCE_CL1;\n"
"\n"
"FCE_EXP:\n"
"    mov.f64 %fd15, 0d0000000000000000;\n" /* sum_e */
"    mov.u32 %r18, 0;\n"
"FCE_EXL:\n"
"    setp.ge.u32 %p2, %r18, %r9; @%p2 bra FCE_GRH;\n"
"    cvt.u64.u32 %rd36, %r18; shl.b64 %rd36, %rd36, 3; add.u64 %rd37, %rd29, %rd36; ld.f64 %fd0, [%rd37];\n"
"    sub.rn.f64 %fd0, %fd0, %fd14;\n"
"    cvt.rn.f32.f64 %f0, %fd0; mul.rn.f32 %f0, %f0, 0f3fb8aa3b; ex2.approx.f32 %f0, %f0; cvt.f64.f32 %fd1, %f0;\n"
"    st.f64 [%rd37], %fd1; add.rn.f64 %fd15, %fd15, %fd1;\n"
"    add.u32 %r18, %r18, 1; bra FCE_EXL;\n"
"\n"
"FCE_GRH:\n"
"    mad.lo.u32 %r21, %r3, %r8, %r16; cvt.u64.u32 %rd33, %r21; add.u64 %rd34, %rd8, %rd33; ld.global.u8 %r22, [%rd34];\n" /* tgt */
"    rcp.rn.f64 %fd9, %fd15;\n"
"    mov.u32 %r18, 0;\n"
"FCE_GHL:\n"
"    setp.ge.u32 %p2, %r18, %r9; @%p2 bra FCE_SLN;\n"
"    cvt.u64.u32 %rd36, %r18; shl.b64 %rd36, %rd36, 3; add.u64 %rd37, %rd29, %rd36; ld.f64 %fd0, [%rd37];\n"
"    mul.rn.f64 %fd0, %fd0, %fd9;\n" /* pr */
"    setp.eq.u32 %p3, %r18, %r22;\n"
"    @!%p3 bra FCE_NTL;\n"
"    max.f64 %fd1, %fd0, 0d3cd203af9ee75616;\n" /* 1e-15 */
"    cvt.rn.f32.f64 %f0, %fd1; lg2.approx.f32 %f0, %f0; mul.rn.f32 %f0, %f0, 0f3f317218; cvt.f64.f32 %fd2, %f0;\n"
"    sub.rn.f64 %fd13, %fd13, %fd2;\n"
"    sub.rn.f64 %fd0, %fd0, 0d3ff0000000000000;\n" /* pr - 1 */
"FCE_NTL:\n"
"    mul.rn.f64 %fd0, %fd0, %fd12;\n" /* dl */
"    add.u32 %r19, %r17, %r18;\n"
"    cvt.u64.u32 %rd33, %r19; shl.b64 %rd33, %rd33, 3; add.u64 %rd34, %rd18, %rd33; red.global.add.f64 [%rd34], %fd0;\n"
"    mul.wide.u32 %rd35, %r19, %r10; shl.b64 %rd35, %rd35, 3;\n"
"    mov.u32 %r20, 0;\n"
"FCE_UPW:\n"
"    setp.ge.u32 %p4, %r20, %r10; @%p4 bra FCE_GHN;\n"
"    cvt.u64.u32 %rd36, %r20; shl.b64 %rd36, %rd36, 3;\n"
"    add.u64 %rd37, %rd25, %rd36; ld.f64 %fd1, [%rd37];\n" /* di */
"    mul.rn.f64 %fd2, %fd0, %fd1;\n"
"    add.u64 %rd38, %rd17, %rd35; add.u64 %rd38, %rd38, %rd36; red.global.add.f64 [%rd38], %fd2;\n"
"    add.u64 %rd38, %rd5, %rd35; add.u64 %rd38, %rd38, %rd36; ld.global.f64 %fd3, [%rd38];\n" /* wr */
"    mul.rn.f64 %fd4, %fd0, %fd3;\n"
"    add.u64 %rd37, %rd26, %rd36; ld.f64 %fd5, [%rd37]; add.rn.f64 %fd5, %fd5, %fd4; st.f64 [%rd37], %fd5;\n"
"    add.u32 %r20, %r20, 1; bra FCE_UPW;\n"
"FCE_GHN:\n"
"    add.u32 %r18, %r18, 1; bra FCE_GHL;\n"
"FCE_SLN:\n"
"    add.u32 %r16, %r16, 1; bra FCE_SL;\n"
"\n"
"    /* 5. Optional Zero-Eq Prototype Centroid Pull: proto_w * mean(||delta - proto[cid]||^2) */\n"
"FCE_PROTO:\n"
"    mul.rn.f64 %fd13, %fd13, %fd12;\n"
"    red.global.add.f64 [%rd19], %fd13;\n"
"    setp.eq.u64 %p1, %rd10, 0; @%p1 bra FCE_P2BWD;\n"
"    setp.le.f64 %p1, %fd10, 0d0000000000000000; @%p1 bra FCE_P2BWD;\n"
"    cvt.u64.u32 %rd33, %r3; shl.b64 %rd33, %rd33, 2; add.u64 %rd34, %rd9, %rd33; ld.global.u32 %r23, [%rd34];\n" /* cid */
"    mul.wide.u32 %rd35, %r23, %r10; shl.b64 %rd35, %rd35, 3;\n"
"    mul.lo.u32 %r24, %r4, %r10; cvt.rn.f64.u32 %fd8, %r24; rcp.rn.f64 %fd8, %fd8;\n"
"    mul.rn.f64 %fd8, %fd8, %fd10; mul.rn.f64 %fd8, %fd8, 0d4000000000000000;\n" /* 2*proto_w/(nb*dtot) */
"    mov.u32 %r20, 0;\n"
"FCE_PRL:\n"
"    setp.ge.u32 %p2, %r20, %r10; @%p2 bra FCE_P2BWD;\n"
"    cvt.u64.u32 %rd36, %r20; shl.b64 %rd36, %rd36, 3;\n"
"    add.u64 %rd37, %rd25, %rd36; ld.f64 %fd0, [%rd37];\n" /* delta[k] */
"    add.u64 %rd38, %rd10, %rd35; add.u64 %rd38, %rd38, %rd36; ld.global.f64 %fd1, [%rd38];\n" /* proto[cid,k] */
"    sub.rn.f64 %fd2, %fd0, %fd1; mul.rn.f64 %fd2, %fd2, %fd8;\n"
"    add.u64 %rd37, %rd26, %rd36; ld.f64 %fd3, [%rd37]; add.rn.f64 %fd3, %fd3, %fd2; st.f64 [%rd37], %fd3;\n"
"    neg.f64 %fd2, %fd2;\n"
"    add.u64 %rd38, %rd11, %rd35; add.u64 %rd38, %rd38, %rd36; red.global.add.f64 [%rd38], %fd2;\n"
"    add.u32 %r20, %r20, 1; bra FCE_PRL;\n"
"\n"
"    /* 6. Pass 2 exact algebraic reverse + STE backprop (-d_delta; la,lb already hold w2e!) */\n"
"FCE_P2BWD:\n"
"    mov.f64 %fd15, 0d0000000000000000;\n" /* max_err */
"    mov.u32 %r13, 0;\n"
"FCE_G2LD:\n"
"    setp.ge.u32 %p1, %r13, %r7; @%p1 bra FCE_P2RL;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 3;\n"
"    add.u64 %rd34, %rd26, %rd33; ld.f64 %fd0, [%rd34]; neg.f64 %fd0, %fd0;\n"
"    add.u64 %rd35, %rd27, %rd33; st.f64 [%rd35], %fd0;\n"
"    add.u32 %r14, %r13, %r7; cvt.u64.u32 %rd36, %r14; shl.b64 %rd36, %rd36, 3;\n"
"    add.u64 %rd34, %rd26, %rd36; ld.f64 %fd1, [%rd34]; neg.f64 %fd1, %fd1;\n"
"    add.u64 %rd35, %rd28, %rd33; st.f64 [%rd35], %fd1;\n"
"    add.u32 %r13, %r13, 1; bra FCE_G2LD;\n"
"\n"
"FCE_P2RL:\n"
"    mov.u32 %r13, %r5;\n"
"FCE_P2R:\n"
"    setp.eq.u32 %p1, %r13, 0; @%p1 bra FCE_E2CHK;\n"
"    sub.u32 %r13, %r13, 1;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 2; add.u64 %rd34, %rd30, %rd33; ld.global.u32 %r14, [%rd34];\n"
"    setp.ge.u32 %p2, %r14, %r6; @%p2 bra FCE_P2R;\n"
"    mul.wide.u32 %rd35, %r14, %r11; shl.b64 %rd35, %rd35, 3;\n"
"    add.u64 %rd36, %rd3, %rd35; add.u64 %rd37, %rd15, %rd35; call _v48_rev_grad, (%rd23, %rd22, %rd28, %rd27, %rd36, %rd37, %r7);\n"
"    add.u64 %rd36, %rd2, %rd35; add.u64 %rd37, %rd14, %rd35; call _v48_rev_grad, (%rd22, %rd23, %rd27, %rd28, %rd36, %rd37, %r7);\n"
"    add.u64 %rd36, %rd1, %rd35; add.u64 %rd37, %rd13, %rd35; call _v48_rev_grad, (%rd23, %rd22, %rd28, %rd27, %rd36, %rd37, %r7);\n"
"    add.u64 %rd36, %rd0, %rd35; add.u64 %rd37, %rd12, %rd35; call _v48_rev_grad, (%rd22, %rd23, %rd27, %rd28, %rd36, %rd37, %r7);\n"
"    bra FCE_P2R;\n"
"\n"
"FCE_E2CHK:\n"
"    mov.u32 %r13, 0;\n"
"FCE_E2L:\n"
"    setp.ge.u32 %p1, %r13, %r7; @%p1 bra FCE_P1BWD;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 3;\n"
"    add.u64 %rd34, %rd22, %rd33; ld.f64 %fd0, [%rd34]; add.u64 %rd35, %rd21, %rd33; ld.f64 %fd1, [%rd35];\n"
"    sub.rn.f64 %fd0, %fd0, %fd1; abs.f64 %fd0, %fd0; max.f64 %fd15, %fd15, %fd0;\n"
"    add.u32 %r14, %r13, %r7; cvt.u64.u32 %rd36, %r14; shl.b64 %rd36, %rd36, 3;\n"
"    add.u64 %rd34, %rd23, %rd33; ld.f64 %fd2, [%rd34]; add.u64 %rd35, %rd21, %rd36; ld.f64 %fd3, [%rd35];\n"
"    sub.rn.f64 %fd2, %fd2, %fd3; abs.f64 %fd2, %fd2; max.f64 %fd15, %fd15, %fd2;\n"
"    /* Load w1e into la, lb and +d_delta into lga, lgb */\n"
"    add.u64 %rd34, %rd24, %rd33; ld.f64 %fd4, [%rd34]; add.u64 %rd35, %rd22, %rd33; st.f64 [%rd35], %fd4;\n"
"    add.u64 %rd34, %rd24, %rd36; ld.f64 %fd5, [%rd34]; add.u64 %rd35, %rd23, %rd33; st.f64 [%rd35], %fd5;\n"
"    add.u64 %rd34, %rd26, %rd33; ld.f64 %fd6, [%rd34]; add.u64 %rd35, %rd27, %rd33; st.f64 [%rd35], %fd6;\n"
"    add.u64 %rd34, %rd26, %rd36; ld.f64 %fd7, [%rd34]; add.u64 %rd35, %rd28, %rd33; st.f64 [%rd35], %fd7;\n"
"    add.u32 %r13, %r13, 1; bra FCE_E2L;\n"
"\n"
"    /* 7. Pass 1 exact algebraic reverse + STE backprop (+d_delta) */\n"
"FCE_P1BWD:\n"
"    mov.u32 %r13, %r5;\n"
"FCE_P1R:\n"
"    setp.eq.u32 %p1, %r13, 0; @%p1 bra FCE_FIN;\n"
"    sub.u32 %r13, %r13, 1;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 2; add.u64 %rd34, %rd30, %rd33; ld.global.u32 %r14, [%rd34];\n"
"    setp.ge.u32 %p2, %r14, %r6; @%p2 bra FCE_P1R;\n"
"    mul.wide.u32 %rd35, %r14, %r11; shl.b64 %rd35, %rd35, 3;\n"
"    add.u64 %rd36, %rd3, %rd35; add.u64 %rd37, %rd15, %rd35; call _v48_rev_grad, (%rd23, %rd22, %rd28, %rd27, %rd36, %rd37, %r7);\n"
"    add.u64 %rd36, %rd2, %rd35; add.u64 %rd37, %rd14, %rd35; call _v48_rev_grad, (%rd22, %rd23, %rd27, %rd28, %rd36, %rd37, %r7);\n"
"    add.u64 %rd36, %rd1, %rd35; add.u64 %rd37, %rd13, %rd35; call _v48_rev_grad, (%rd23, %rd22, %rd28, %rd27, %rd36, %rd37, %r7);\n"
"    add.u64 %rd36, %rd0, %rd35; add.u64 %rd37, %rd12, %rd35; call _v48_rev_grad, (%rd22, %rd23, %rd27, %rd28, %rd36, %rd37, %r7);\n"
"    bra FCE_P1R;\n"
"\n"
"FCE_FIN:\n"
"    mov.u32 %r13, 0;\n"
"FCE_FINL:\n"
"    setp.ge.u32 %p1, %r13, %r7; @%p1 bra FCE_WERR;\n"
"    cvt.u64.u32 %rd33, %r13; shl.b64 %rd33, %rd33, 3;\n"
"    add.u64 %rd34, %rd27, %rd33; ld.f64 %fd0, [%rd34]; add.u64 %rd35, %rd16, %rd33; red.global.add.f64 [%rd35], %fd0;\n"
"    add.u32 %r14, %r13, %r7; cvt.u64.u32 %rd36, %r14; shl.b64 %rd36, %rd36, 3;\n"
"    add.u64 %rd34, %rd28, %rd33; ld.f64 %fd1, [%rd34]; add.u64 %rd35, %rd16, %rd36; red.global.add.f64 [%rd35], %fd1;\n"
"    add.u64 %rd34, %rd22, %rd33; ld.f64 %fd2, [%rd34]; add.u64 %rd35, %rd4, %rd33; ld.global.f64 %fd3, [%rd35];\n"
"    sub.rn.f64 %fd2, %fd2, %fd3; add.u64 %rd35, %rd21, %rd33; ld.f64 %fd4, [%rd35];\n"
"    sub.rn.f64 %fd2, %fd2, %fd4; abs.f64 %fd2, %fd2; max.f64 %fd15, %fd15, %fd2;\n"
"    add.u64 %rd34, %rd23, %rd33; ld.f64 %fd5, [%rd34]; add.u64 %rd35, %rd4, %rd36; ld.global.f64 %fd6, [%rd35];\n"
"    sub.rn.f64 %fd5, %fd5, %fd6; add.u64 %rd35, %rd21, %rd36; ld.f64 %fd7, [%rd35];\n"
"    sub.rn.f64 %fd5, %fd5, %fd7; abs.f64 %fd5, %fd5; max.f64 %fd15, %fd15, %fd5;\n"
"    add.u32 %r13, %r13, 1; bra FCE_FINL;\n"
"\n"
"FCE_WERR:\n"
"    add.u64 %rd33, %rd19, 8; red.global.add.f64 [%rd33], %fd15;\n" /* sum of max_err -> 0.0 iff every sample 0.0! */
"FCE_DONE:\n"
"    ret;\n"
"}\n"
"\n"
"/* --- Helper: 4-bit parity & 4x3 slice mv4 --- */\n"
".func (.reg .u32 res) _v48_par4(.reg .u32 x) {\n"
"    .reg .u32 %r0, %r1;\n"
"    and.b32 %r0, x, 15; shr.u32 %r1, 0x6996, %r0; and.b32 res, %r1, 1; ret;\n"
"}\n"
"\n"
"/* --- Helper: Evaluate nonlinear S_16 restore error --- */\n"
".func (.reg .u32 err_out) _v48_eval_nl_rest(.reg .u64 pP, .reg .u32 L) {\n"
"    .local .align 4 .b8 lcnt[16];\n"
"    .reg .u32 %r<16>;\n"
"    .reg .u64 %rd<6>;\n"
"    .reg .pred %p<6>;\n"
"    cvta.local.u64 %rd0, lcnt;\n"
"    mov.u32 %r0, 0;\n" /* err */
"    mov.u32 %r1, 0;\n" /* used */
"    mov.u32 %r2, 0;\n" /* r = 0..15 */
"NLR_R:\n"
"    setp.ge.u32 %p0, %r2, 16; @%p0 bra NLR_D;\n"
"    st.u32 [%rd0], 0; st.u32 [%rd0+4], 0; st.u32 [%rd0+8], 0; st.u32 [%rd0+12], 0;\n"
"    mov.u32 %r3, 0;\n" /* best_v */
"    mov.u32 %r4, 0;\n" /* best_c */
"    mov.u32 %r5, 8;\n" /* x = 8..15 */
"NLR_X:\n"
"    setp.ge.u32 %p1, %r5, 16; @%p1 bra NLR_RN;\n"
"    xor.b32 %r6, %r2, %r5;\n" /* st = r ^ x */
"    mov.u32 %r7, 0;\n" /* q = 0..L-1 */
"NLR_Q:\n"
"    setp.ge.u32 %p2, %r7, L; @%p2 bra NLR_XU;\n"
"    shl.b32 %r8, %r7, 4; add.u32 %r8, %r8, %r6; cvt.u64.u32 %rd1, %r8; add.u64 %rd2, pP, %rd1;\n"
"    ld.u8 %r6, [%rd2]; xor.b32 %r6, %r6, %r5;\n"
"    add.u32 %r7, %r7, 1; bra NLR_Q;\n"
"NLR_XU:\n"
"    cvt.u64.u32 %rd1, %r6; add.u64 %rd2, %rd0, %rd1; ld.u8 %r9, [%rd2]; add.u32 %r9, %r9, 1; st.u8 [%rd2], %r9;\n"
"    setp.gt.u32 %p3, %r9, %r4; @%p3 mov.u32 %r4, %r9; @%p3 mov.u32 %r3, %r6;\n"
"    add.u32 %r5, %r5, 1; bra NLR_X;\n"
"NLR_RN:\n"
"    sub.u32 %r10, 8, %r4; add.u32 %r0, %r0, %r10;\n"
"    mov.u32 %r11, 1; shl.b32 %r11, %r11, %r3; and.b32 %r12, %r1, %r11;\n"
"    setp.ne.u32 %p4, %r12, 0; @%p4 add.u32 %r0, %r0, 4;\n"
"    or.b32 %r1, %r1, %r11;\n"
"    add.u32 %r2, %r2, 1; bra NLR_R;\n"
"NLR_D:\n"
"    mov.u32 err_out, %r0; ret;\n"
"}\n"
"\n"
"/* --- Helper: Evaluate nonlinear S_16 exact 96-bit F_2 Gaussian AND contra --- */\n"
".func (.reg .u32 c_out) _v48_eval_nl_contra(.reg .u64 pP, .reg .u32 L) {\n"
"    .local .align 8 .b8 lp0[768];\n"  /* 96 * 8 */
"    .local .align 8 .b8 lp1[768];\n"
"    .local .align 4 .b8 lpr[96];\n"
"    .reg .u32 %r<16>;\n"
"    .reg .u64 %rd<16>;\n"
"    .reg .pred %p<8>;\n"
"    cvta.local.u64 %rd0, lp0; cvta.local.u64 %rd1, lp1; cvta.local.u64 %rd2, lpr;\n"
"    add.u32 %r0, L, 1; shl.b32 %r0, %r0, 4;\n" /* n_cols = 16*(L+1) */
"    mov.u32 %r1, 0;\n"
"NLC_Z:\n"
"    setp.ge.u32 %p0, %r1, %r0; @%p0 bra NLC_GO;\n"
"    cvt.u64.u32 %rd3, %r1; shl.b64 %rd4, %rd3, 3;\n"
"    add.u64 %rd5, %rd0, %rd4; st.u64 [%rd5], 0;\n"
"    add.u64 %rd5, %rd1, %rd4; st.u64 [%rd5], 0;\n"
"    add.u64 %rd5, %rd2, %rd3; st.u8 [%rd5], 0;\n"
"    add.u32 %r1, %r1, 1; bra NLC_Z;\n"
"NLC_GO:\n"
"    mov.u32 %r2, 0;\n" /* contra */
"    mov.u32 %r3, 0;\n" /* r = 0..15 */
"NLC_R:\n"
"    setp.ge.u32 %p0, %r3, 16; @%p0 bra NLC_D;\n"
"    mov.u32 %r4, 8;\n" /* x = 8..15 */
"NLC_X:\n"
"    setp.ge.u32 %p1, %r4, 16; @%p1 bra NLC_RN;\n"
"    mov.u64 %rd6, 1; shl.b64 %rd6, %rd6, %r3;\n" /* w0 */
"    mov.u64 %rd7, 0;\n" /* w1 */
"    xor.b32 %r5, %r3, %r4;\n" /* st = r ^ x */
"    mov.u32 %r6, 0;\n" /* q = 0..L-1 */
"NLC_Q:\n"
"    setp.ge.u32 %p2, %r6, L; @%p2 bra NLC_G;\n"
"    add.u32 %r7, %r6, 1; shl.b32 %r7, %r7, 4; add.u32 %r7, %r7, %r5;\n" /* b */
"    setp.lt.u32 %p3, %r7, 64; @!%p3 bra NLC_B1;\n"
"    mov.u64 %rd8, 1; shl.b64 %rd8, %rd8, %r7; xor.b64 %rd6, %rd6, %rd8; bra NLC_QN;\n"
"NLC_B1:\n"
"    sub.u32 %r8, %r7, 64; mov.u64 %rd8, 1; shl.b64 %rd8, %rd8, %r8; xor.b64 %rd7, %rd7, %rd8;\n"
"NLC_QN:\n"
"    add.u32 %r9, %r6, 1; setp.ge.u32 %p3, %r9, L; @%p3 bra NLC_QINC;\n"
"    shl.b32 %r10, %r6, 4; add.u32 %r10, %r10, %r5; cvt.u64.u32 %rd3, %r10; add.u64 %rd4, pP, %rd3;\n"
"    ld.u8 %r5, [%rd4]; xor.b32 %r5, %r5, %r4;\n"
"NLC_QINC:\n"
"    add.u32 %r6, %r6, 1; bra NLC_Q;\n"
"NLC_G:\n"
"    setp.eq.u32 %p2, %r4, 15; selp.u32 %r11, 1, 0, %p2;\n" /* rhs */
"NLC_GL:\n"
"    or.b64 %rd9, %rd6, %rd7; setp.eq.u64 %p3, %rd9, 0; @%p3 bra NLC_GE;\n"
"    setp.ne.u64 %p4, %rd7, 0; @%p4 bra NLC_C1;\n"
"    clz.b64 %r12, %rd6; sub.u32 %r12, 63, %r12; bra NLC_CP;\n"
"NLC_C1:\n"
"    clz.b64 %r12, %rd7; sub.u32 %r12, 127, %r12;\n"
"NLC_CP:\n"
"    cvt.u64.u32 %rd3, %r12; shl.b64 %rd4, %rd3, 3;\n"
"    add.u64 %rd10, %rd0, %rd4; ld.u64 %rd11, [%rd10];\n"
"    add.u64 %rd12, %rd1, %rd4; ld.u64 %rd13, [%rd12];\n"
"    or.b64 %rd9, %rd11, %rd13; setp.eq.u64 %p5, %rd9, 0; @%p5 bra NLC_INS;\n"
"    xor.b64 %rd6, %rd6, %rd11; xor.b64 %rd7, %rd7, %rd13;\n"
"    add.u64 %rd14, %rd2, %rd3; ld.u8 %r13, [%rd14]; xor.b32 %r11, %r11, %r13;\n"
"    bra NLC_GL;\n"
"NLC_INS:\n"
"    st.u64 [%rd10], %rd6; st.u64 [%rd12], %rd7;\n"
"    add.u64 %rd14, %rd2, %rd3; st.u8 [%rd14], %r11;\n"
"    mov.u32 %r11, 0;\n"
"NLC_GE:\n"
"    setp.ne.u32 %p3, %r11, 0; @%p3 add.u32 %r2, %r2, 1;\n"
"    add.u32 %r4, %r4, 1; bra NLC_X;\n"
"NLC_RN:\n"
"    add.u32 %r3, %r3, 1; bra NLC_R;\n"
"NLC_D:\n"
"    mov.u32 c_out, %r2; ret;\n"
"}\n"
"\n"
"/* === Kernel 13B: GPU-Resident Unrestricted Nonlinear S_16 Slice Permutation SA === */\n"
".visible .entry v48_ptx_wall3_nl_slice_sa(\n"
"    .param .u32 p_L, .param .u64 p_seed, .param .u32 p_nchains, .param .u32 p_steps,\n"
"    .param .u32 p_maxhits, .param .u64 p_hit_cids, .param .u64 p_counters\n"
") {\n"
"    .local .align 4 .b8 lP[96];\n"
"    .reg .u32 %r<34>;\n"
"    .reg .u64 %rd<16>;\n"
"    .reg .pred %p<12>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2;\n" /* cid */
"    ld.param.u32 %r4, [p_nchains];\n"
"    setp.ge.u32 %p0, %r3, %r4; @%p0 bra SA_DONE;\n"
"    ld.param.u32 %r5, [p_L]; ld.param.u64 %rd0, [p_seed];\n"
"    ld.param.u32 %r6, [p_steps]; ld.param.u32 %r7, [p_maxhits];\n"
"    ld.param.u64 %rd1, [p_hit_cids]; ld.param.u64 %rd2, [p_counters];\n"
"    cvta.local.u64 %rd3, lP;\n"
"\n"
"    /* Seed rng identically to CPU */\n"
"    add.u32 %r8, %r3, 1; cvt.u64.u32 %rd4, %r8; mul.lo.u64 %rd4, %rd4, 0x9E3779B97F4A7C15;\n"
"    xor.b64 %rd4, %rd0, %rd4; call (%rd4), _v48_sm64, (%rd4);\n"
"\n"
"    /* Init P[q][s] = (q>=2) ? Q4*s : s  (Q4 rows = 2, 3, 8, 12) */\n"
"    mov.u32 %r9, 0;\n"
"SA_IQ:\n"
"    setp.ge.u32 %p1, %r9, %r5; @%p1 bra SA_KICK;\n"
"    mov.u32 %r10, 0;\n"
"SA_IS:\n"
"    setp.ge.u32 %p2, %r10, 16; @%p2 bra SA_IQN;\n"
"    mov.u32 %r11, %r10;\n"
"    setp.lt.u32 %p3, %r9, 2; @%p3 bra SA_IST;\n"
"    and.b32 %r12, %r10, 2; call (%r13), _v48_par4, (%r12);\n"
"    and.b32 %r12, %r10, 3; call (%r14), _v48_par4, (%r12); shl.b32 %r14, %r14, 1; or.b32 %r13, %r13, %r14;\n"
"    and.b32 %r12, %r10, 8; call (%r14), _v48_par4, (%r12); shl.b32 %r14, %r14, 2; or.b32 %r13, %r13, %r14;\n"
"    and.b32 %r12, %r10, 12; call (%r14), _v48_par4, (%r12); shl.b32 %r14, %r14, 3; or.b32 %r11, %r13, %r14;\n"
"SA_IST:\n"
"    shl.b32 %r15, %r9, 4; add.u32 %r15, %r15, %r10; cvt.u64.u32 %rd5, %r15; add.u64 %rd6, %rd3, %rd5; st.u8 [%rd6], %r11;\n"
"    add.u32 %r10, %r10, 1; bra SA_IS;\n"
"SA_IQN:\n"
"    add.u32 %r9, %r9, 1; bra SA_IQ;\n"
"\n"
"SA_KICK:\n"
"    rem.u32 %r16, %r3, 12; add.u32 %r16, %r16, 3;\n" /* kicks */
"    mov.u32 %r9, 0;\n"
"SA_KL:\n"
"    setp.ge.u32 %p1, %r9, %r16; @%p1 bra SA_EVAL0;\n"
"    call (%rd4), _v48_sm64, (%rd4);\n"
"    cvt.u64.u32 %rd5, %r5; rem.u64 %rd6, %rd4, %rd5; cvt.u32.u64 %r17, %rd6;\n" /* gq */
"    shr.u64 %rd7, %rd4, 8; cvt.u32.u64 %r18, %rd7; and.b32 %r18, %r18, 15;\n"  /* a */
"    shr.u64 %rd7, %rd4, 12; cvt.u32.u64 %r19, %rd7; and.b32 %r19, %r19, 15;\n" /* b */
"    shl.b32 %r20, %r17, 4;\n"
"    add.u32 %r21, %r20, %r18; cvt.u64.u32 %rd5, %r21; add.u64 %rd6, %rd3, %rd5; ld.u8 %r22, [%rd6];\n"
"    add.u32 %r23, %r20, %r19; cvt.u64.u32 %rd7, %r23; add.u64 %rd8, %rd3, %rd7; ld.u8 %r24, [%rd8];\n"
"    st.u8 [%rd6], %r24; st.u8 [%rd8], %r22;\n"
"    add.u32 %r9, %r9, 1; bra SA_KL;\n"
"\n"
"SA_EVAL0:\n"
"    call (%r25), _v48_eval_nl_rest, (%rd3, %r5);\n"   /* cur_r */
"    call (%r26), _v48_eval_nl_contra, (%rd3, %r5);\n" /* cur_c */
"    mul.lo.u32 %r27, %r25, 6; mad.lo.u32 %r27, %r26, 4, %r27;\n" /* cur_obj */
"    mov.u32 %r28, %r25; mov.u32 %r29, %r26; mov.u32 %r30, %r27;\n" /* best_r, best_c, best_obj */
"    mov.u64 %rd9, 0;\n" /* accepted */
"    div.u32 %r31, %r6, 3;\n" /* s1_cut */
"    shl.b32 %r32, %r6, 1; div.u32 %r32, %r32, 3;\n" /* s2_cut */
"    mov.u32 %r9, 0;\n" /* st */
"\n"
"SA_LOOP:\n"
"    setp.ge.u32 %p1, %r9, %r6; @%p1 bra SA_FIN;\n"
"    or.b32 %r10, %r25, %r26; setp.eq.u32 %p2, %r10, 0; @%p2 bra SA_FIN;\n"
"    call (%rd4), _v48_sm64, (%rd4);\n"
"    cvt.u64.u32 %rd5, %r5; rem.u64 %rd6, %rd4, %rd5; cvt.u32.u64 %r17, %rd6;\n" /* gq */
"    shr.u64 %rd7, %rd4, 8; cvt.u32.u64 %r18, %rd7; and.b32 %r18, %r18, 15;\n"  /* a */
"    shr.u64 %rd7, %rd4, 12; rem.u64 %rd8, %rd7, 15; cvt.u32.u64 %r19, %rd8;\n"  /* b */
"    setp.ge.u32 %p3, %r19, %r18; @%p3 add.u32 %r19, %r19, 1;\n"
"    shl.b32 %r20, %r17, 4;\n"
"    add.u32 %r21, %r20, %r18; cvt.u64.u32 %rd5, %r21; add.u64 %rd10, %rd3, %rd5; ld.u8 %r22, [%rd10];\n"
"    add.u32 %r23, %r20, %r19; cvt.u64.u32 %rd7, %r23; add.u64 %rd11, %rd3, %rd7; ld.u8 %r24, [%rd11];\n"
"    st.u8 [%rd10], %r24; st.u8 [%rd11], %r22;\n"
"\n"
"    call (%r11), _v48_eval_nl_rest, (%rd3, %r5);\n" /* nr */
"    add.u32 %r12, %r25, 6;\n"
"    setp.le.u32 %p3, %r11, %r12; @!%p3 bra SA_SKIP_C;\n"
"    call (%r13), _v48_eval_nl_contra, (%rd3, %r5); bra SA_OBJ;\n"
"SA_SKIP_C:\n"
"    add.u32 %r13, %r26, 12;\n"
"SA_OBJ:\n"
"    mul.lo.u32 %r14, %r11, 6; mad.lo.u32 %r14, %r13, 4, %r14;\n" /* nobj */
"    setp.le.u32 %p4, %r14, %r27; @%p4 bra SA_ACC;\n"
"    sub.u32 %r15, %r14, %r27;\n" /* diff */
"    setp.gt.u32 %p5, %r15, 16; @%p5 bra SA_REJ;\n"
"    setp.lt.u32 %p6, %r9, %r31; @%p6 mov.u32 %r33, 3; @%p6 bra SA_MET;\n"
"    setp.lt.u32 %p7, %r9, %r32; selp.u32 %r33, 5, 8, %p7;\n"
"SA_MET:\n"
"    call (%rd4), _v48_sm64, (%rd4);\n"
"    add.u32 %r12, %r15, %r33; sub.u32 %r12, %r12, 1; div.u32 %r12, %r12, %r33;\n"
"    shr.u32 %r12, 256, %r12;\n"
"    cvt.u32.u64 %r15, %rd4; and.b32 %r15, %r15, 255;\n"
"    setp.lt.u32 %p8, %r15, %r12; @%p8 bra SA_ACC;\n"
"SA_REJ:\n"
"    st.u8 [%rd10], %r22; st.u8 [%rd11], %r24; bra SA_NEXT;\n"
"SA_ACC:\n"
"    mov.u32 %r25, %r11; mov.u32 %r26, %r13; mov.u32 %r27, %r14;\n"
"    add.u64 %rd9, %rd9, 1;\n"
"    setp.lt.u32 %p5, %r14, %r30; @%p5 bra SA_UPD_B;\n"
"    setp.eq.u32 %p6, %r11, 0; @!%p6 bra SA_NEXT;\n"
"    setp.gt.u32 %p7, %r28, 0; @%p7 bra SA_UPD_B;\n"
"    setp.lt.u32 %p8, %r13, %r29; @!%p8 bra SA_NEXT;\n"
"SA_UPD_B:\n"
"    mov.u32 %r28, %r11; mov.u32 %r29, %r13; mov.u32 %r30, %r14;\n"
"SA_NEXT:\n"
"    add.u32 %r9, %r9, 1; bra SA_LOOP;\n"
"\n"
"SA_FIN:\n"
"    /* counters[0]=tot_acc, [1]=zero_hits, [2]=packed min((best_r<<32)|best_c), [3]=num_hits */\n"
"    red.global.add.u64 [%rd2], %rd9;\n"
"    cvt.u64.u32 %rd12, %r28; shl.b64 %rd12, %rd12, 32; cvt.u64.u32 %rd13, %r29; or.b64 %rd12, %rd12, %rd13;\n"
"    add.u64 %rd14, %rd2, 16; red.global.min.u64 [%rd14], %rd12;\n"
"    or.b32 %r10, %r28, %r29; setp.eq.u32 %p1, %r10, 0; @!%p1 bra SA_ST_R0;\n"
"    add.u64 %rd14, %rd2, 8; red.global.add.u64 [%rd14], 1;\n"
"SA_ST_R0:\n"
"    setp.ne.u32 %p2, %r28, 0; @%p2 bra SA_DONE;\n"
"    setp.eq.u32 %p3, %r7, 0; @%p3 bra SA_DONE;\n"
"    add.u64 %rd14, %rd2, 24; atom.global.add.u64 %rd15, [%rd14], 1;\n"
"    cvt.u64.u32 %rd13, %r7; setp.ge.u64 %p4, %rd15, %rd13; @%p4 bra SA_DONE;\n"
"    shl.b64 %rd15, %rd15, 2; add.u64 %rd14, %rd1, %rd15; st.global.u32 [%rd14], %r3;\n"
"SA_DONE:\n"
"    ret;\n"
"}\n"
"\n"
"/* === Kernel 13C: RTX 3060 4x3 Linear-Slice Hunter (t=5 L=4 & t=6 L=5) === */\n"
".visible .entry v48_ptx_wall3_s32_slice_hunt(\n"
"    .param .u32 p_L, .param .u64 p_seed, .param .u32 p_nslices,\n"
"    .param .u32 p_maxtids, .param .u64 p_tids_out, .param .u64 p_counters\n"
") {\n"
"    .local .align 4 .b8 lC[24];\n"    /* C[5][4] uint8 */
"    .local .align 8 .b8 lp0[768];\n"
"    .local .align 8 .b8 lp1[768];\n"
"    .local .align 4 .b8 lpr[96];\n"
"    .reg .u32 %r<24>;\n"
"    .reg .u64 %rd<18>;\n"
"    .reg .pred %p<10>;\n"
"    mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
"    mad.lo.u32 %r3, %r0, %r1, %r2;\n" /* tid */
"    ld.param.u32 %r4, [p_nslices];\n"
"    setp.ge.u32 %p0, %r3, %r4; @%p0 bra SL_DONE;\n"
"    ld.param.u32 %r5, [p_L]; ld.param.u64 %rd0, [p_seed];\n"
"    ld.param.u32 %r6, [p_maxtids]; ld.param.u64 %rd1, [p_tids_out]; ld.param.u64 %rd2, [p_counters];\n"
"    cvta.local.u64 %rd3, lC; cvta.local.u64 %rd4, lp0; cvta.local.u64 %rd5, lp1; cvta.local.u64 %rd6, lpr;\n"
"\n"
"    /* Generate C[0..L-1][0..3] identically to CPU */\n"
"    st.u8 [%rd3+0], 1; st.u8 [%rd3+1], 2; st.u8 [%rd3+2], 4; st.u8 [%rd3+3], 0;\n"
"    add.u32 %r7, %r3, 1; cvt.u64.u32 %rd7, %r7; mul.lo.u64 %rd7, %rd7, 0x9E3779B97F4A7C15;\n"
"    xor.b64 %rd7, %rd0, %rd7; call (%rd7), _v48_sm64, (%rd7);\n"
"    setp.eq.u32 %p1, %r5, 4; and.b32 %r8, %r3, 1; setp.ne.u32 %p2, %r8, 0; and.pred %p1, %p1, %p2;\n"
"    mov.u32 %r9, 1;\n"
"SL_GJ:\n"
"    setp.ge.u32 %p3, %r9, %r5; @%p3 bra SL_ZP;\n"
"    call (%rd7), _v48_sm64, (%rd7);\n"
"    mov.u32 %r10, 0;\n"
"SL_GR:\n"
"    setp.ge.u32 %p4, %r10, 4; @%p4 bra SL_GJN;\n"
"    shl.b32 %r11, %r10, 3; shr.u64 %rd8, %rd7, %r11; cvt.u32.u64 %r12, %rd8; and.b32 %r12, %r12, 31;\n"
"    @!%p1 bra SL_GRAW;\n"
"    and.b32 %r13, %r12, 3; setp.eq.u32 %p5, %r13, 0; shr.u32 %r14, %r12, 2; and.b32 %r14, %r14, 7;\n"
"    selp.u32 %r12, 0, %r14, %p5; bra SL_GST;\n"
"SL_GRAW:\n"
"    and.b32 %r12, %r12, 7;\n"
"SL_GST:\n"
"    shl.b32 %r15, %r9, 2; add.u32 %r15, %r15, %r10; cvt.u64.u32 %rd9, %r15; add.u64 %rd10, %rd3, %rd9; st.u8 [%rd10], %r12;\n"
"    add.u32 %r10, %r10, 1; bra SL_GR;\n"
"SL_GJN:\n"
"    add.u32 %r9, %r9, 1; bra SL_GJ;\n"
"\n"
"SL_ZP:\n"
"    add.u32 %r16, %r5, 1; shl.b32 %r16, %r16, 4;\n"
"    mov.u32 %r9, 0;\n"
"SL_ZPL:\n"
"    setp.ge.u32 %p3, %r9, %r16; @%p3 bra SL_EV;\n"
"    cvt.u64.u32 %rd9, %r9; shl.b64 %rd10, %rd9, 3;\n"
"    add.u64 %rd11, %rd4, %rd10; st.u64 [%rd11], 0;\n"
"    add.u64 %rd11, %rd5, %rd10; st.u64 [%rd11], 0;\n"
"    add.u64 %rd11, %rd6, %rd9; st.u8 [%rd11], 0;\n"
"    add.u32 %r9, %r9, 1; bra SL_ZPL;\n"
"\n"
"SL_EV:\n"
"    mov.u32 %r17, 0;\n" /* contra */
"    mov.u32 %r9, 0;\n"  /* r = 0..15 */
"SL_R:\n"
"    setp.ge.u32 %p3, %r9, 16; @%p3 bra SL_FIN;\n"
"    mov.u32 %r10, 0;\n" /* x = 0..7 */
"SL_X:\n"
"    setp.ge.u32 %p4, %r10, 8; @%p4 bra SL_RN;\n"
"    mov.u64 %rd12, 1; shl.b64 %rd12, %rd12, %r9;\n" /* w0 */
"    mov.u64 %rd13, 0;\n" /* w1 */
"    mov.u32 %r11, 0;\n" /* j = 0..L-1 */
"SL_J:\n"
"    setp.ge.u32 %p5, %r11, %r5; @%p5 bra SL_GA;\n"
"    shl.b32 %r12, %r11, 2; cvt.u64.u32 %rd9, %r12; add.u64 %rd10, %rd3, %rd9;\n"
"    ld.u8 %r13, [%rd10+0]; and.b32 %r13, %r13, %r10; call (%r14), _v48_par4, (%r13);\n"
"    ld.u8 %r13, [%rd10+1]; and.b32 %r13, %r13, %r10; call (%r15), _v48_par4, (%r13); shl.b32 %r15, %r15, 1; or.b32 %r14, %r14, %r15;\n"
"    ld.u8 %r13, [%rd10+2]; and.b32 %r13, %r13, %r10; call (%r15), _v48_par4, (%r13); shl.b32 %r15, %r15, 2; or.b32 %r14, %r14, %r15;\n"
"    ld.u8 %r13, [%rd10+3]; and.b32 %r13, %r13, %r10; call (%r15), _v48_par4, (%r13); shl.b32 %r15, %r15, 3; or.b32 %r14, %r14, %r15;\n"
"    xor.b32 %r14, %r14, %r9;\n"
"    add.u32 %r15, %r11, 1; shl.b32 %r15, %r15, 4; add.u32 %r15, %r15, %r14;\n"
"    setp.lt.u32 %p6, %r15, 64; @!%p6 bra SL_B1;\n"
"    mov.u64 %rd14, 1; shl.b64 %rd14, %rd14, %r15; xor.b64 %rd12, %rd12, %rd14; bra SL_JN;\n"
"SL_B1:\n"
"    sub.u32 %r15, %r15, 64; mov.u64 %rd14, 1; shl.b64 %rd14, %rd14, %r15; xor.b64 %rd13, %rd13, %rd14;\n"
"SL_JN:\n"
"    add.u32 %r11, %r11, 1; bra SL_J;\n"
"SL_GA:\n"
"    setp.eq.u32 %p5, %r10, 7; selp.u32 %r18, 1, 0, %p5;\n"
"SL_GAL:\n"
"    or.b64 %rd14, %rd12, %rd13; setp.eq.u64 %p6, %rd14, 0; @%p6 bra SL_GAE;\n"
"    setp.ne.u64 %p7, %rd13, 0; @%p7 bra SL_C1;\n"
"    clz.b64 %r19, %rd12; sub.u32 %r19, 63, %r19; bra SL_CP;\n"
"SL_C1:\n"
"    clz.b64 %r19, %rd13; sub.u32 %r19, 127, %r19;\n"
"SL_CP:\n"
"    cvt.u64.u32 %rd9, %r19; shl.b64 %rd10, %rd9, 3;\n"
"    add.u64 %rd15, %rd4, %rd10; ld.u64 %rd16, [%rd15];\n"
"    add.u64 %rd17, %rd5, %rd10; ld.u64 %rd8, [%rd17];\n"
"    or.b64 %rd14, %rd16, %rd8; setp.eq.u64 %p8, %rd14, 0; @%p8 bra SL_INS;\n"
"    xor.b64 %rd12, %rd12, %rd16; xor.b64 %rd13, %rd13, %rd8;\n"
"    add.u64 %rd11, %rd6, %rd9; ld.u8 %r20, [%rd11]; xor.b32 %r18, %r18, %r20;\n"
"    bra SL_GAL;\n"
"SL_INS:\n"
"    st.u64 [%rd15], %rd12; st.u64 [%rd17], %rd13;\n"
"    add.u64 %rd11, %rd6, %rd9; st.u8 [%rd11], %r18; mov.u32 %r18, 0;\n"
"SL_GAE:\n"
"    setp.ne.u32 %p6, %r18, 0; @%p6 add.u32 %r17, %r17, 1;\n"
"    add.u32 %r10, %r10, 1; bra SL_X;\n"
"SL_RN:\n"
"    add.u32 %r9, %r9, 1; bra SL_R;\n"
"\n"
"SL_FIN:\n"
"    /* counters[0]=zero_cnt, [1]=min_contra, [2]=n_tids */\n"
"    cvt.u64.u32 %rd9, %r17; add.u64 %rd10, %rd2, 8; red.global.min.u64 [%rd10], %rd9;\n"
"    setp.ne.u32 %p3, %r17, 0; @%p3 bra SL_DONE;\n"
"    red.global.add.u64 [%rd2], 1;\n"
"    add.u64 %rd10, %rd2, 16; atom.global.add.u64 %rd11, [%rd10], 1;\n"
"    cvt.u64.u32 %rd12, %r6; setp.ge.u64 %p4, %rd11, %rd12; @%p4 bra SL_DONE;\n"
"    shl.b64 %rd11, %rd11, 2; add.u64 %rd13, %rd1, %rd11; st.global.u32 [%rd13], %r3;\n"
"SL_DONE:\n"
"    ret;\n"
"}\n";

typedef struct {
    int ready;
    void *dl;
    CUcontext ctx;
    CUmodule mod;
    CUfunction fn_fused_ce;
    CUfunction fn_nl_sa;
    CUfunction fn_slice;
    fn_cuCtxSetCurrent cuCtxSetCurrent;
    fn_cuCtxSynchronize cuCtxSynchronize;
    fn_cuMemAlloc cuMemAlloc;
    fn_cuMemFree cuMemFree;
    fn_cuMemcpyHtoD cuMemcpyHtoD;
    fn_cuMemcpyDtoH cuMemcpyDtoH;
    fn_cuMemsetD8 cuMemsetD8;
    fn_cuLaunchKernel cuLaunchKernel;
} v48_cuda_t;

static v48_cuda_t G_V48 = {0};

static int _v48_init_cuda(void) {
    if (G_V48.ready > 0) {
        G_V48.cuCtxSetCurrent(G_V48.ctx);
        return 0;
    }
    if (G_V48.ready < 0) return -1;

    void *dl = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!dl) { G_V48.ready = -1; return -1; }

    fn_cuInit p_init = (fn_cuInit)dlsym(dl, "cuInit");
    fn_cuDeviceGet p_dget = (fn_cuDeviceGet)dlsym(dl, "cuDeviceGet");
    fn_cuCtxCreate p_ccre = (fn_cuCtxCreate)dlsym(dl, "cuCtxCreate_v2");
    fn_cuModuleLoadData p_mld = (fn_cuModuleLoadData)dlsym(dl, "cuModuleLoadData");
    fn_cuModuleGetFunction p_mgf = (fn_cuModuleGetFunction)dlsym(dl, "cuModuleGetFunction");

    G_V48.cuCtxSetCurrent = (fn_cuCtxSetCurrent)dlsym(dl, "cuCtxSetCurrent");
    G_V48.cuCtxSynchronize = (fn_cuCtxSynchronize)dlsym(dl, "cuCtxSynchronize");
    G_V48.cuMemAlloc = (fn_cuMemAlloc)dlsym(dl, "cuMemAlloc_v2");
    G_V48.cuMemFree = (fn_cuMemFree)dlsym(dl, "cuMemFree_v2");
    G_V48.cuMemcpyHtoD = (fn_cuMemcpyHtoD)dlsym(dl, "cuMemcpyHtoD_v2");
    G_V48.cuMemcpyDtoH = (fn_cuMemcpyDtoH)dlsym(dl, "cuMemcpyDtoH_v2");
    G_V48.cuMemsetD8 = (fn_cuMemsetD8)dlsym(dl, "cuMemsetD8_v2");
    G_V48.cuLaunchKernel = (fn_cuLaunchKernel)dlsym(dl, "cuLaunchKernel");

    if (!p_init || !p_dget || !p_ccre || !p_mld || !p_mgf || !G_V48.cuLaunchKernel || !G_V48.cuMemsetD8) {
        G_V48.ready = -1; return -1;
    }
    CUdevice dev = 0;
    if (p_init(0) != 0 || p_dget(&dev, 0) != 0 || p_ccre(&G_V48.ctx, 0, dev) != 0) {
        G_V48.ready = -1; return -1;
    }
    if (p_mld(&G_V48.mod, V48_PTX_SRC) != 0) {
        G_V48.ready = -1; return -1;
    }
    if (p_mgf(&G_V48.fn_fused_ce, G_V48.mod, "v48_ptx_sl4_fused_ce_o1_step") != 0 ||
        p_mgf(&G_V48.fn_nl_sa, G_V48.mod, "v48_ptx_wall3_nl_slice_sa") != 0 ||
        p_mgf(&G_V48.fn_slice, G_V48.mod, "v48_ptx_wall3_s32_slice_hunt") != 0) {
        G_V48.ready = -1; return -1;
    }
    G_V48.dl = dl;
    G_V48.ready = 1;
    return 0;
}

int v48_gpu_available(void) {
    return (_v48_init_cuda() == 0) ? 1 : 0;
}

/* =========================================================================
 * 4. GPU Entrypoints for Move 3: Nonlinear SA & 4x3 Slice Lift Hunter
 * ========================================================================= */

int v48_gpu_wall3_nl_slice_sa(
    uint32_t t_calls,
    uint64_t base_seed,
    uint32_t n_chains,
    uint32_t sa_steps,
    uint32_t max_hits,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    v48_wall3_hit_t *hits_out,
    v48_sa_summary_t *summary_out
) {
    if (t_calls < 5u || t_calls > 6u || n_chains == 0u) return -2;
    if (max_hits > V48_MAX_HITS) max_hits = V48_MAX_HITS;
    if ((size_t)granted_vram_mib < 16u) return -3;
    if (_v48_init_cuda() != 0) return -4;

    const uint32_t L = t_calls - 1u;
    CUdeviceptr d_cids = 0, d_cnt = 0;
    uint32_t *h_cids = NULL;
    int rc = 0;
    size_t cid_bytes = (size_t)(max_hits > 0u ? max_hits : 1u) * sizeof(uint32_t);
    if (G_V48.cuMemAlloc(&d_cids, cid_bytes) != 0 ||
        G_V48.cuMemAlloc(&d_cnt, 4u * sizeof(uint64_t)) != 0) {
        rc = -5; goto cleanup;
    }

    uint64_t init_cnt[4] = { 0ULL, 0ULL, 0xFFFFFFFFFFFFFFFFULL, 0ULL };
    G_V48.cuMemcpyHtoD(d_cnt, init_cnt, sizeof(init_cnt));

    uint32_t p_L = L, p_nc = n_chains, p_st = sa_steps, p_mh = max_hits;
    uint64_t p_sd = base_seed;
    void *args[7] = { &p_L, &p_sd, &p_nc, &p_st, &p_mh, &d_cids, &d_cnt };
    unsigned int block = 128u;
    unsigned int grid = (n_chains + block - 1u) / block;

    double tk0 = _now_ms();
    if (G_V48.cuLaunchKernel(G_V48.fn_nl_sa, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, args, NULL) != 0 ||
        G_V48.cuCtxSynchronize() != 0) {
        rc = -6; goto cleanup;
    }
    double kms = _now_ms() - tk0;
    if (yield_us > 0u) _sleep_us(yield_us);

    uint64_t out_cnt[4] = {0};
    G_V48.cuMemcpyDtoH(out_cnt, d_cnt, sizeof(out_cnt));
    uint32_t stored = (uint32_t)(out_cnt[3] < (uint64_t)max_hits ? out_cnt[3] : (uint64_t)max_hits);

    if (hits_out && stored > 0u) {
        h_cids = (uint32_t *)malloc(cid_bytes);
        if (h_cids) {
            G_V48.cuMemcpyDtoH(h_cids, d_cids, (size_t)stored * sizeof(uint32_t));
            for (uint32_t i = 0; i < stored; ++i) {
                uint32_t br = 0u, bc = 0u;
                uint64_t acc = 0ULL;
                uint8_t best_P[6][16];
                _cpu_run_one_nl_sa_chain(L, base_seed, h_cids[i], sa_steps, &br, &bc, &acc, best_P);
                v48_wall3_hit_t *h = &hits_out[i];
                memset(h, 0, sizeof(*h));
                h->seed = base_seed;
                h->chain_id = h_cids[i];
                h->s_bits = 4u;
                h->t_calls = t_calls;
                h->restore_errors = br;
                h->and_contra = bc;
                h->gate_count = L;
                for (uint32_t q = 0; q < L; ++q) memcpy(h->gates[q], best_P[q], 16u);
            }
        }
    }

    if (summary_out) {
        summary_out->total_evals = (uint64_t)n_chains * (uint64_t)(sa_steps + 1u);
        summary_out->total_accepted = out_cnt[0];
        summary_out->zero_contra_hits = out_cnt[1];
        summary_out->n_chains = n_chains;
        summary_out->sa_steps = sa_steps;
        summary_out->best_restore_err = (uint32_t)(out_cnt[2] >> 32);
        summary_out->best_and_contra = (uint32_t)(out_cnt[2] & 0xFFFFFFFFULL);
        summary_out->num_hits_stored = stored;
        summary_out->kernel_ms = kms;
        summary_out->used_gpu = 1;
    }

cleanup:
    if (h_cids) free(h_cids);
    if (d_cnt) G_V48.cuMemFree(d_cnt);
    if (d_cids) G_V48.cuMemFree(d_cids);
    return rc;
}

int v48_gpu_wall3_s32_slice_lift(
    uint32_t t_calls,
    uint64_t base_seed,
    uint32_t n_slices,
    uint32_t max_witnesses,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    v48_s32_t6_witness_t *witnesses_out,
    v48_slice_summary_t *summary_out
) {
    if (t_calls < 5u || t_calls > 6u || n_slices == 0u) return -2;
    if ((size_t)granted_vram_mib < 16u) return -3;
    if (_v48_init_cuda() != 0) return -4;

    const uint32_t L = t_calls - 1u;
    const uint32_t max_tids = 512u;
    CUdeviceptr d_tids = 0, d_cnt = 0;
    uint32_t h_tids[512];
    int rc = 0;
    if (G_V48.cuMemAlloc(&d_tids, (size_t)max_tids * sizeof(uint32_t)) != 0 ||
        G_V48.cuMemAlloc(&d_cnt, 3u * sizeof(uint64_t)) != 0) {
        rc = -5; goto cleanup;
    }

    uint64_t init_cnt[3] = { 0ULL, 0xFFFFFFFFULL, 0ULL };
    G_V48.cuMemcpyHtoD(d_cnt, init_cnt, sizeof(init_cnt));

    uint32_t p_L = L, p_ns = n_slices, p_mt = max_tids;
    uint64_t p_sd = base_seed;
    void *args[6] = { &p_L, &p_sd, &p_ns, &p_mt, &d_tids, &d_cnt };
    unsigned int block = 128u;
    unsigned int grid = (n_slices + block - 1u) / block;

    double tk0 = _now_ms();
    if (G_V48.cuLaunchKernel(G_V48.fn_slice, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, args, NULL) != 0 ||
        G_V48.cuCtxSynchronize() != 0) {
        rc = -6; goto cleanup;
    }
    double kms = _now_ms() - tk0;
    if (yield_us > 0u) _sleep_us(yield_us);

    uint64_t out_cnt[3] = {0};
    G_V48.cuMemcpyDtoH(out_cnt, d_cnt, sizeof(out_cnt));
    uint32_t n_found = (uint32_t)(out_cnt[2] < (uint64_t)max_tids ? out_cnt[2] : (uint64_t)max_tids);
    if (n_found > 0u) {
        G_V48.cuMemcpyDtoH(h_tids, d_tids, (size_t)n_found * sizeof(uint32_t));
    }

    double tl0 = _now_ms();
    uint32_t lifted = 0u;
    if (t_calls == 6u && witnesses_out && max_witnesses > 0u && n_found > 0u) {
        for (uint32_t i = 0; i < n_found && lifted < max_witnesses; ++i) {
            uint8_t C[5][4];
            _gen_4x3_slice(5u, base_seed, h_tids[i], C);
            v48_s32_t6_witness_t w;
            memset(&w, 0, sizeof(w));
            w.tid = h_tids[i];
            if (_try_lift_L5_and_build_s32(C, &w)) {
                witnesses_out[lifted++] = w;
            }
        }
    }
    double lms = _now_ms() - tl0;

    if (summary_out) {
        summary_out->total_slices = (uint64_t)n_slices;
        summary_out->zero_contra_slices = out_cnt[0];
        summary_out->lifted_witnesses = lifted;
        summary_out->min_contra = (uint32_t)out_cnt[1];
        summary_out->kernel_ms = kms;
        summary_out->lift_ms = lms;
        summary_out->used_gpu = 1;
    }

cleanup:
    if (d_cnt) G_V48.cuMemFree(d_cnt);
    if (d_tids) G_V48.cuMemFree(d_tids);
    return rc;
}

/* =========================================================================
 * 5. Move 2: Turbo Single-Launch GPU-Resident 4-Shear SL(2d) Trainer
 *    + OpenMP Eq/Ortho + Zero-Eq Prototype Pull + High-Precision Group Polish!
 * ========================================================================= */

typedef struct { double *m; double *v; size_t n; } _v48_adam_t;

static void _v48_adam_step(double *p, const double *g, _v48_adam_t *ab, double lr, double bc1, double bc2) {
    for (size_t i = 0; i < ab->n; ++i) {
        ab->m[i] = 0.9 * ab->m[i] + 0.1 * g[i];
        ab->v[i] = 0.999 * ab->v[i] + 0.001 * g[i] * g[i];
        p[i] -= lr * (ab->m[i] / bc1) / (sqrt(ab->v[i] / bc2) + 1e-8);
    }
}

static void _v48_build_gen_mat(
    const double *m1, const double *m2, const double *m3, const double *m4,
    uint32_t dh, double *R_out
) {
    uint32_t d_tot = 2u * dh;
    for (uint32_t row = 0; row < d_tot; ++row) {
        double a[V48_MAX_DHALF] = {0}, b[V48_MAX_DHALF] = {0};
        if (row < dh) a[row] = 1.0; else b[row - dh] = 1.0;
        for (uint32_t j = 0; j < dh; ++j) { double s=0; for (uint32_t i=0;i<dh;++i) s+=a[i]*m1[i*dh+j]; b[j]+=s; }
        for (uint32_t j = 0; j < dh; ++j) { double s=0; for (uint32_t i=0;i<dh;++i) s+=b[i]*m2[i*dh+j]; a[j]+=s; }
        for (uint32_t j = 0; j < dh; ++j) { double s=0; for (uint32_t i=0;i<dh;++i) s+=a[i]*m3[i*dh+j]; b[j]+=s; }
        for (uint32_t j = 0; j < dh; ++j) { double s=0; for (uint32_t i=0;i<dh;++i) s+=b[i]*m4[i*dh+j]; a[j]+=s; }
        for (uint32_t j = 0; j < dh; ++j) {
            R_out[row * d_tot + j] = a[j];
            R_out[row * d_tot + dh + j] = b[j];
        }
    }
}

static void _v48_accum_ortho_eq_omp(
    const double *m1, const double *m2, const double *m3, const double *m4,
    uint32_t n_tokens, uint32_t dh, double ortho_w,
    const uint32_t *eq_a, const uint32_t *eq_la,
    const uint32_t *eq_b, const uint32_t *eq_lb,
    uint32_t n_eq, uint32_t eq_max_len, double eq_w,
    int n_threads,
    double *gm1, double *gm2, double *gm3, double *gm4,
    double *out_ortho_err, double *out_eq_err
) {
    const uint32_t d_tot = 2u * dh;
    const uint32_t d2 = d_tot * d_tot;
    const uint32_t mat_sz = dh * dh;
    double R[V48_MAX_TOKENS][32 * 32];
    double gR[V48_MAX_TOKENS][32 * 32];
    memset(gR, 0, (size_t)n_tokens * sizeof(gR[0]));

    for (uint32_t g = 0; g < n_tokens; ++g) {
        size_t off = (size_t)g * mat_sz;
        _v48_build_gen_mat(m1 + off, m2 + off, m3 + off, m4 + off, dh, R[g]);
    }

    double max_ortho = 0.0;
    if (ortho_w > 0.0 || out_ortho_err) {
        double scale = 4.0 * ortho_w / (double)(n_tokens * d2);
        for (uint32_t g = 0; g < n_tokens; ++g) {
            double diff[32 * 32];
            for (uint32_t i = 0; i < d_tot; ++i) {
                for (uint32_t j = 0; j < d_tot; ++j) {
                    double dot = 0.0;
                    for (uint32_t k = 0; k < d_tot; ++k) dot += R[g][k * d_tot + i] * R[g][k * d_tot + j];
                    double d = dot - ((i == j) ? 1.0 : 0.0);
                    diff[i * d_tot + j] = d;
                    if (fabs(d) > max_ortho) max_ortho = fabs(d);
                }
            }
            if (ortho_w > 0.0) {
                for (uint32_t i = 0; i < d_tot; ++i) {
                    for (uint32_t j = 0; j < d_tot; ++j) {
                        double acc = 0.0;
                        for (uint32_t k = 0; k < d_tot; ++k) acc += R[g][i * d_tot + k] * diff[k * d_tot + j];
                        gR[g][i * d_tot + j] += scale * acc;
                    }
                }
            }
        }
    }

    double max_eq = 0.0;
    if ((eq_w > 0.0 || out_eq_err) && n_eq > 0u && eq_a && eq_b && eq_la && eq_lb) {
        double scale = 2.0 * eq_w / (double)(n_eq * d2);
        int nt = n_threads > 1 ? n_threads : 1;
        if ((uint32_t)nt > n_eq) nt = (int)n_eq;

        #pragma omp parallel num_threads(nt)
        {
            double lgR[V48_MAX_TOKENS][32 * 32];
            memset(lgR, 0, (size_t)n_tokens * sizeof(lgR[0]));
            double l_max_eq = 0.0;

            #pragma omp for schedule(static)
            for (uint32_t p = 0; p < n_eq; ++p) {
                double pa[16][32 * 32], pb[16][32 * 32];
                uint32_t la = eq_la[p], lb = eq_lb[p];
                if (la > 15u) la = 15u;
                if (lb > 15u) lb = 15u;
                memset(pa[0], 0, (size_t)d2 * sizeof(double));
                memset(pb[0], 0, (size_t)d2 * sizeof(double));
                for (uint32_t i = 0; i < d_tot; ++i) {
                    pa[0][i * d_tot + i] = 1.0;
                    pb[0][i * d_tot + i] = 1.0;
                }
                for (uint32_t t = 0; t < la; ++t) {
                    uint32_t tok = eq_a[(size_t)p * eq_max_len + t];
                    for (uint32_t i = 0; i < d_tot; ++i) {
                        for (uint32_t j = 0; j < d_tot; ++j) {
                            double s = 0.0;
                            for (uint32_t k = 0; k < d_tot; ++k) s += pa[t][i * d_tot + k] * R[tok][k * d_tot + j];
                            pa[t + 1][i * d_tot + j] = s;
                        }
                    }
                }
                for (uint32_t t = 0; t < lb; ++t) {
                    uint32_t tok = eq_b[(size_t)p * eq_max_len + t];
                    for (uint32_t i = 0; i < d_tot; ++i) {
                        for (uint32_t j = 0; j < d_tot; ++j) {
                            double s = 0.0;
                            for (uint32_t k = 0; k < d_tot; ++k) s += pb[t][i * d_tot + k] * R[tok][k * d_tot + j];
                            pb[t + 1][i * d_tot + j] = s;
                        }
                    }
                }
                double ga_cur[32 * 32], gb_cur[32 * 32];
                for (uint32_t k = 0; k < d2; ++k) {
                    double df = pa[la][k] - pb[lb][k];
                    if (fabs(df) > l_max_eq) l_max_eq = fabs(df);
                    ga_cur[k] = scale * df;
                    gb_cur[k] = -scale * df;
                }
                if (eq_w > 0.0) {
                    for (uint32_t tt = la; tt > 0u; --tt) {
                        uint32_t t = tt - 1u;
                        uint32_t tok = eq_a[(size_t)p * eq_max_len + t];
                        double nxt[32 * 32];
                        for (uint32_t i = 0; i < d_tot; ++i) {
                            for (uint32_t j = 0; j < d_tot; ++j) {
                                double s1 = 0.0, s2 = 0.0;
                                for (uint32_t k = 0; k < d_tot; ++k) {
                                    s1 += pa[t][k * d_tot + i] * ga_cur[k * d_tot + j];
                                    s2 += ga_cur[i * d_tot + k] * R[tok][j * d_tot + k];
                                }
                                lgR[tok][i * d_tot + j] += s1;
                                nxt[i * d_tot + j] = s2;
                            }
                        }
                        memcpy(ga_cur, nxt, (size_t)d2 * sizeof(double));
                    }
                    for (uint32_t tt = lb; tt > 0u; --tt) {
                        uint32_t t = tt - 1u;
                        uint32_t tok = eq_b[(size_t)p * eq_max_len + t];
                        double nxt[32 * 32];
                        for (uint32_t i = 0; i < d_tot; ++i) {
                            for (uint32_t j = 0; j < d_tot; ++j) {
                                double s1 = 0.0, s2 = 0.0;
                                for (uint32_t k = 0; k < d_tot; ++k) {
                                    s1 += pb[t][k * d_tot + i] * gb_cur[k * d_tot + j];
                                    s2 += gb_cur[i * d_tot + k] * R[tok][j * d_tot + k];
                                }
                                lgR[tok][i * d_tot + j] += s1;
                                nxt[i * d_tot + j] = s2;
                            }
                        }
                        memcpy(gb_cur, nxt, (size_t)d2 * sizeof(double));
                    }
                }
            }

            #pragma omp critical
            {
                if (l_max_eq > max_eq) max_eq = l_max_eq;
                if (eq_w > 0.0) {
                    for (uint32_t g = 0; g < n_tokens; ++g) {
                        for (uint32_t k = 0; k < d2; ++k) gR[g][k] += lgR[g][k];
                    }
                }
            }
        }
    }

    if (out_ortho_err) *out_ortho_err = max_ortho;
    if (out_eq_err) *out_eq_err = max_eq;
    if (ortho_w <= 0.0 && eq_w <= 0.0) return;

    for (uint32_t g = 0; g < n_tokens; ++g) {
        size_t off = (size_t)g * mat_sz;
        const double *M1 = m1 + off, *M2 = m2 + off, *M3 = m3 + off, *M4 = m4 + off;
        for (uint32_t row = 0; row < d_tot; ++row) {
            double a0[V48_MAX_DHALF] = {0}, b0[V48_MAX_DHALF] = {0};
            double a1[V48_MAX_DHALF], b1[V48_MAX_DHALF], b2[V48_MAX_DHALF];
            if (row < dh) a0[row] = 1.0; else b0[row - dh] = 1.0;
            for (uint32_t j = 0; j < dh; ++j) { double s=0; for (uint32_t i=0;i<dh;++i) s+=a0[i]*M1[i*dh+j]; b1[j]=b0[j]+s; }
            for (uint32_t j = 0; j < dh; ++j) { double s=0; for (uint32_t i=0;i<dh;++i) s+=b1[i]*M2[i*dh+j]; a1[j]=a0[j]+s; }
            for (uint32_t j = 0; j < dh; ++j) { double s=0; for (uint32_t i=0;i<dh;++i) s+=a1[i]*M3[i*dh+j]; b2[j]=b1[j]+s; }
            double ga[V48_MAX_DHALF], gb[V48_MAX_DHALF];
            for (uint32_t j = 0; j < dh; ++j) {
                ga[j] = gR[g][row * d_tot + j];
                gb[j] = gR[g][row * d_tot + dh + j];
            }
            for (uint32_t i = 0; i < dh; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < dh; ++j) { gm4[off + i*dh + j] += b2[i]*ga[j]; acc += M4[i*dh+j]*ga[j]; }
                gb[i] += acc;
            }
            for (uint32_t i = 0; i < dh; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < dh; ++j) { gm3[off + i*dh + j] += a1[i]*gb[j]; acc += M3[i*dh+j]*gb[j]; }
                ga[i] += acc;
            }
            for (uint32_t i = 0; i < dh; ++i) {
                double acc = 0.0;
                for (uint32_t j = 0; j < dh; ++j) { gm2[off + i*dh + j] += b1[i]*ga[j]; acc += M2[i*dh+j]*ga[j]; }
                gb[i] += acc;
            }
            for (uint32_t i = 0; i < dh; ++i) {
                for (uint32_t j = 0; j < dh; ++j) { gm1[off + i*dh + j] += a0[i]*gb[j]; }
            }
        }
    }
}

static inline void _v48_cpu_shear(const double *src, double *dst, const double *mat, uint32_t dh, int sub_f) {
    for (uint32_t j = 0; j < dh; ++j) {
        double acc = 0.0;
        for (uint32_t i = 0; i < dh; ++i) acc += src[i] * mat[i * dh + j];
        double q = _q16(acc);
        dst[j] = sub_f ? (dst[j] - q) : (dst[j] + q);
    }
}

static inline void _v48_cpu_rev_grad(const double *s, double *d, double *gs, const double *gd, const double *m, double *gm, uint32_t dh) {
    _v48_cpu_shear(s, d, m, dh, 1);
    for (uint32_t i = 0; i < dh; ++i) {
        double si = s[i], acc = 0.0;
        for (uint32_t j = 0; j < dh; ++j) {
            gm[i * dh + j] += si * gd[j];
            acc += m[i * dh + j] * gd[j];
        }
        gs[i] += acc;
    }
}

static void _v48_cpu_fused_ce_o1_step(
    const double *m1, const double *m2, const double *m3, const double *m4,
    const double *eq, const double *w_head, const double *b_head,
    const uint32_t *padded_words, const uint8_t *tgts, const uint32_t *cids,
    const double *protos, double *gprotos,
    double *gm1, double *gm2, double *gm3, double *gm4,
    double *ge, double *gw, double *gb,
    double *out_loss, double *out_err,
    uint32_t n_train, uint32_t max_len, uint32_t n_tokens, uint32_t dh,
    uint32_t n_slots, uint32_t n_classes, uint32_t n_total_classes,
    double proto_w, double tape_std, uint64_t ep_seed, int n_threads
) {
    const uint32_t d_tot = 2u * dh;
    const uint32_t mat_sz = dh * dh;
    const size_t total_m = (size_t)n_tokens * mat_sz;
    const uint32_t n_out = n_slots * n_classes;
    const double inv_ns = 1.0 / (double)(n_train * n_slots);
    const double psc = (proto_w > 0.0 && protos && gprotos && cids)
        ? (2.0 * proto_w / (double)(n_train * d_tot)) : 0.0;

    memset(gm1, 0, total_m * sizeof(double));
    memset(gm2, 0, total_m * sizeof(double));
    memset(gm3, 0, total_m * sizeof(double));
    memset(gm4, 0, total_m * sizeof(double));
    memset(ge, 0, (size_t)d_tot * sizeof(double));
    memset(gw, 0, (size_t)n_out * d_tot * sizeof(double));
    memset(gb, 0, (size_t)n_out * sizeof(double));
    if (gprotos && n_total_classes > 0u) memset(gprotos, 0, (size_t)n_total_classes * d_tot * sizeof(double));

    double tot_loss = 0.0, tot_err = 0.0;

    #pragma omp parallel num_threads(n_threads)
    {
        double lgm1[V48_MAX_TOKENS * 256], lgm2[V48_MAX_TOKENS * 256];
        double lgm3[V48_MAX_TOKENS * 256], lgm4[V48_MAX_TOKENS * 256];
        double lge[32], lgw[64 * 32], lgb[64], lgp[V48_MAX_CLASSES * 32];
        memset(lgm1, 0, total_m * sizeof(double));
        memset(lgm2, 0, total_m * sizeof(double));
        memset(lgm3, 0, total_m * sizeof(double));
        memset(lgm4, 0, total_m * sizeof(double));
        memset(lge, 0, (size_t)d_tot * sizeof(double));
        memset(lgw, 0, (size_t)n_out * d_tot * sizeof(double));
        memset(lgb, 0, (size_t)n_out * sizeof(double));
        if (psc > 0.0) memset(lgp, 0, (size_t)n_total_classes * d_tot * sizeof(double));
        double l_loss = 0.0, l_err = 0.0;

        #pragma omp for schedule(static)
        for (uint32_t idx = 0; idx < n_train; ++idx) {
            double w0[32], a[16], b[16], w1e[32], del[32], dd[32] = {0}, ga[16], gb_v[16];
            uint64_t rng = ep_seed ^ ((uint64_t)(idx + 1u) * 0x9E3779B97F4A7C15ULL);
            for (uint32_t k = 0; k < d_tot; ++k) {
                rng = _sm64(rng);
                uint32_t u = (uint32_t)(rng & 65535u) + (uint32_t)((rng >> 16) & 65535u)
                           + (uint32_t)((rng >> 32) & 65535u) + (uint32_t)((rng >> 48) & 65535u);
                w0[k] = _q16(((double)((int32_t)u - 131070)) * 2.002716064453125e-5 * tape_std);
            }
            const uint32_t *wseq = padded_words + (size_t)idx * max_len;
            for (uint32_t j = 0; j < dh; ++j) { a[j] = w0[j] + eq[j]; b[j] = w0[dh + j] + eq[dh + j]; }
            for (uint32_t t = 0; t < max_len; ++t) {
                uint32_t g = wseq[t]; if (g >= n_tokens) continue;
                size_t off = (size_t)g * mat_sz;
                _v48_cpu_shear(a, b, m1 + off, dh, 0); _v48_cpu_shear(b, a, m2 + off, dh, 0);
                _v48_cpu_shear(a, b, m3 + off, dh, 0); _v48_cpu_shear(b, a, m4 + off, dh, 0);
            }
            for (uint32_t j = 0; j < dh; ++j) { w1e[j] = a[j]; w1e[dh + j] = b[j]; a[j] = w0[j]; b[j] = w0[dh + j]; }
            for (uint32_t t = 0; t < max_len; ++t) {
                uint32_t g = wseq[t]; if (g >= n_tokens) continue;
                size_t off = (size_t)g * mat_sz;
                _v48_cpu_shear(a, b, m1 + off, dh, 0); _v48_cpu_shear(b, a, m2 + off, dh, 0);
                _v48_cpu_shear(a, b, m3 + off, dh, 0); _v48_cpu_shear(b, a, m4 + off, dh, 0);
            }
            for (uint32_t j = 0; j < dh; ++j) { del[j] = w1e[j] - a[j]; del[dh + j] = w1e[dh + j] - b[j]; }

            for (uint32_t sl = 0; sl < n_slots; ++sl) {
                double logits[16], mx = -1e19;
                uint32_t bo = sl * n_classes;
                for (uint32_t c = 0; c < n_classes; ++c) {
                    double s = b_head[bo + c];
                    const double *wr = w_head + (size_t)(bo + c) * d_tot;
                    for (uint32_t k = 0; k < d_tot; ++k) s += wr[k] * del[k];
                    logits[c] = s; if (s > mx) mx = s;
                }
                double se = 0.0;
                for (uint32_t c = 0; c < n_classes; ++c) { logits[c] = exp(logits[c] - mx); se += logits[c]; }
                uint32_t tgt = tgts[(size_t)idx * n_slots + sl];
                for (uint32_t c = 0; c < n_classes; ++c) {
                    double pr = logits[c] / se;
                    if (c == tgt) l_loss -= log(pr > 1e-15 ? pr : 1e-15) * inv_ns;
                    double dl = (pr - ((c == tgt) ? 1.0 : 0.0)) * inv_ns;
                    lgb[bo + c] += dl;
                    const double *wr = w_head + (size_t)(bo + c) * d_tot;
                    double *gwr = lgw + (size_t)(bo + c) * d_tot;
                    for (uint32_t k = 0; k < d_tot; ++k) { gwr[k] += dl * del[k]; dd[k] += dl * wr[k]; }
                }
            }
            if (psc > 0.0) {
                uint32_t cid = cids[idx];
                const double *pr_v = protos + (size_t)cid * d_tot;
                double *gpr_v = lgp + (size_t)cid * d_tot;
                for (uint32_t k = 0; k < d_tot; ++k) {
                    double df = (del[k] - pr_v[k]) * psc;
                    dd[k] += df; gpr_v[k] -= df;
                }
            }

            /* Pass 2 reverse (-dd) */
            for (uint32_t j = 0; j < dh; ++j) { ga[j] = -dd[j]; gb_v[j] = -dd[dh + j]; }
            for (uint32_t tt = max_len; tt > 0u; --tt) {
                uint32_t g = wseq[tt - 1u]; if (g >= n_tokens) continue;
                size_t off = (size_t)g * mat_sz;
                _v48_cpu_rev_grad(b, a, gb_v, ga, m4 + off, lgm4 + off, dh);
                _v48_cpu_rev_grad(a, b, ga, gb_v, m3 + off, lgm3 + off, dh);
                _v48_cpu_rev_grad(b, a, gb_v, ga, m2 + off, lgm2 + off, dh);
                _v48_cpu_rev_grad(a, b, ga, gb_v, m1 + off, lgm1 + off, dh);
            }
            double s_err = 0.0;
            for (uint32_t j = 0; j < dh; ++j) {
                double e1 = fabs(a[j] - w0[j]);
                double e2 = fabs(b[j] - w0[dh + j]);
                if (e1 > s_err) s_err = e1;
                if (e2 > s_err) s_err = e2;
                a[j] = w1e[j]; b[j] = w1e[dh + j]; ga[j] = dd[j]; gb_v[j] = dd[dh + j];
            }
            /* Pass 1 reverse (+dd) */
            for (uint32_t tt = max_len; tt > 0u; --tt) {
                uint32_t g = wseq[tt - 1u]; if (g >= n_tokens) continue;
                size_t off = (size_t)g * mat_sz;
                _v48_cpu_rev_grad(b, a, gb_v, ga, m4 + off, lgm4 + off, dh);
                _v48_cpu_rev_grad(a, b, ga, gb_v, m3 + off, lgm3 + off, dh);
                _v48_cpu_rev_grad(b, a, gb_v, ga, m2 + off, lgm2 + off, dh);
                _v48_cpu_rev_grad(a, b, ga, gb_v, m1 + off, lgm1 + off, dh);
            }
            for (uint32_t j = 0; j < dh; ++j) {
                lge[j] += ga[j]; lge[dh + j] += gb_v[j];
                double e1 = fabs((a[j] - eq[j]) - w0[j]);
                double e2 = fabs((b[j] - eq[dh + j]) - w0[dh + j]);
                if (e1 > s_err) s_err = e1;
                if (e2 > s_err) s_err = e2;
            }
            l_err += s_err;
        }

        #pragma omp critical
        {
            tot_loss += l_loss; tot_err += l_err;
            for (size_t k = 0; k < total_m; ++k) {
                gm1[k] += lgm1[k]; gm2[k] += lgm2[k]; gm3[k] += lgm3[k]; gm4[k] += lgm4[k];
            }
            for (uint32_t j = 0; j < d_tot; ++j) ge[j] += lge[j];
            for (size_t k = 0; k < (size_t)n_out * d_tot; ++k) gw[k] += lgw[k];
            for (uint32_t j = 0; j < n_out; ++j) gb[j] += lgb[j];
            if (psc > 0.0) {
                for (size_t k = 0; k < (size_t)n_total_classes * d_tot; ++k) gprotos[k] += lgp[k];
            }
        }
    }
    *out_loss = tot_loss;
    *out_err = tot_err;
}

int v48_sl4_train_turbo(
    double *s1,
    double *s2,
    double *s3,
    double *s4,
    double *e_init,
    double *w_head,
    double *b_head,
    const uint32_t *train_words,
    const uint32_t *train_lens,
    const uint8_t  *train_targets,
    const uint32_t *train_class_ids,
    uint32_t n_total_classes,
    uint32_t n_train,
    uint32_t max_len,
    uint32_t n_tokens,
    uint32_t d_half,
    uint32_t n_slots,
    uint32_t n_classes,
    const uint32_t *eq_word_a,
    const uint32_t *eq_len_a,
    const uint32_t *eq_word_b,
    const uint32_t *eq_len_b,
    uint32_t n_eq_pairs,
    uint32_t eq_max_len,
    uint32_t epochs,
    uint32_t polish_steps,
    double lr,
    double ortho_weight,
    double eq_weight,
    double proto_weight,
    double tape_std,
    uint64_t seed,
    int use_gpu,
    uint32_t granted_vram_mib,
    uint32_t yield_us,
    int n_threads,
    double *out_final_loss,
    double *out_ortho_err,
    double *out_eq_err,
    double *out_max_restore_err,
    double *out_elapsed_ms
) {
    if (!s1 || !s2 || !s3 || !s4 || !e_init || !w_head || !b_head) return -1;
    if (!train_words || !train_lens || !train_targets || n_train == 0u) return -1;
    if (d_half == 0u || d_half > V48_MAX_DHALF || n_tokens == 0u || n_tokens > V48_MAX_TOKENS) return -2;
    if (n_slots > 8u || n_classes > 8u || n_total_classes > V48_MAX_CLASSES) return -2;
    if (n_threads < 1) n_threads = 1;

    double t0 = _now_ms();
    const uint32_t d_tot = 2u * d_half;
    const uint32_t n_out = n_slots * n_classes;
    const size_t total_m = (size_t)n_tokens * d_half * d_half;
    const size_t m_bytes = total_m * sizeof(double);
    const size_t wh_bytes = (size_t)n_out * d_tot * sizeof(double);
    const size_t bh_bytes = (size_t)n_out * sizeof(double);
    const size_t w_bytes = (size_t)n_train * max_len * sizeof(uint32_t);
    const size_t t_bytes = (size_t)n_train * n_slots;
    const int use_proto = (proto_weight > 0.0 && train_class_ids && n_total_classes > 0u) ? 1 : 0;
    const size_t pr_count = use_proto ? ((size_t)n_total_classes * d_tot) : 1u;

    int gpu_active = 0;
    if (use_gpu && (size_t)granted_vram_mib >= 16u && _v48_init_cuda() == 0) {
        gpu_active = 1;
    }

    uint32_t *padded_words = (uint32_t *)malloc(w_bytes);
    /* Pack params & grads into 1 contiguous HtoD block and 1 contiguous DtoH block -> 4x less PCIe overhead! */
    const size_t n_m = total_m;
    const size_t n_eq_el = d_tot;
    const size_t n_wh_el = (size_t)n_out * d_tot;
    const size_t n_bh_el = n_out;
    const size_t param_el = 4u * n_m + n_eq_el + n_wh_el + n_bh_el + pr_count;
    const size_t grad_el = 4u * n_m + n_eq_el + n_wh_el + n_bh_el + pr_count + 2u;
    const size_t param_bytes = param_el * sizeof(double);
    const size_t grad_bytes = grad_el * sizeof(double);

    double *h_params = (double *)calloc(param_el, sizeof(double));
    double *h_grads = (double *)calloc(grad_el, sizeof(double));
    double *gs1 = (double *)malloc(m_bytes), *gs2 = (double *)malloc(m_bytes);
    double *gs3 = (double *)malloc(m_bytes), *gs4 = (double *)malloc(m_bytes);
    double *adam_raw = (double *)calloc(2u * (4u * total_m + d_tot + (size_t)n_out * d_tot + n_out + pr_count), sizeof(double));

    if (!padded_words || !h_params || !h_grads || !gs1 || !gs2 || !gs3 || !gs4 || !adam_raw) {
        free(padded_words); free(h_params); free(h_grads);
        free(gs1); free(gs2); free(gs3); free(gs4); free(adam_raw);
        return -7;
    }

    const size_t off_m1 = 0u;
    const size_t off_m2 = n_m;
    const size_t off_m3 = 2u * n_m;
    const size_t off_m4 = 3u * n_m;
    const size_t off_eq = 4u * n_m;
    const size_t off_wh = off_eq + n_eq_el;
    const size_t off_bh = off_wh + n_wh_el;
    const size_t off_pr = off_bh + n_bh_el;
    const size_t off_ler = off_pr + pr_count;

    double *m1 = h_params + off_m1, *m2 = h_params + off_m2, *m3 = h_params + off_m3, *m4 = h_params + off_m4;
    double *eq = h_params + off_eq, *hp_wh = h_params + off_wh, *hp_bh = h_params + off_bh;
    double *protos = h_params + off_pr;
    double *gm1 = h_grads + off_m1, *gm2 = h_grads + off_m2, *gm3 = h_grads + off_m3, *gm4 = h_grads + off_m4;
    double *ge = h_grads + off_eq, *gw = h_grads + off_wh, *gb = h_grads + off_bh;
    double *gprotos = h_grads + off_pr, *h_ler = h_grads + off_ler;

    for (uint32_t i = 0; i < n_train; ++i) {
        uint32_t L = train_lens[i];
        for (uint32_t t = 0; t < max_len; ++t) {
            padded_words[(size_t)i * max_len + t] = (t < L) ? train_words[(size_t)i * max_len + t] : n_tokens;
        }
    }
    if (use_proto) {
        uint64_t r_p = _sm64(seed ^ 0x55AA1234ULL);
        for (size_t k = 0; k < pr_count; ++k) {
            r_p = _sm64(r_p);
            protos[k] = (((double)(int64_t)(r_p >> 33)) * (1.0 / 2147483648.0) - 0.5) * 0.6;
        }
    }

    double *ap = adam_raw;
    _v48_adam_t a_s1 = { ap, ap + total_m, total_m }; ap += 2u * total_m;
    _v48_adam_t a_s2 = { ap, ap + total_m, total_m }; ap += 2u * total_m;
    _v48_adam_t a_s3 = { ap, ap + total_m, total_m }; ap += 2u * total_m;
    _v48_adam_t a_s4 = { ap, ap + total_m, total_m }; ap += 2u * total_m;
    _v48_adam_t a_e  = { ap, ap + d_tot, d_tot }; ap += 2u * d_tot;
    _v48_adam_t a_w  = { ap, ap + (size_t)n_out * d_tot, (size_t)n_out * d_tot }; ap += 2u * (size_t)n_out * d_tot;
    _v48_adam_t a_b  = { ap, ap + n_out, n_out }; ap += 2u * n_out;
    _v48_adam_t a_pr = { ap, ap + pr_count, pr_count };

    CUdeviceptr d_params = 0, d_grads = 0, dwords = 0, dtgts = 0, dcids = 0;
    CUdeviceptr dm1 = 0, dm2 = 0, dm3 = 0, dm4 = 0, deq = 0, dwh = 0, dbh = 0, dpr = 0;
    CUdeviceptr dgm1 = 0, dgm2 = 0, dgm3 = 0, dgm4 = 0, dge = 0, dgw = 0, dgb = 0, dgpr = 0, dler = 0;
    if (gpu_active) {
        if (G_V48.cuMemAlloc(&d_params, param_bytes) != 0 ||
            G_V48.cuMemAlloc(&d_grads, grad_bytes) != 0 ||
            G_V48.cuMemAlloc(&dwords, w_bytes) != 0 ||
            G_V48.cuMemAlloc(&dtgts, t_bytes) != 0) {
            gpu_active = 0;
        } else {
            G_V48.cuMemcpyHtoD(dwords, padded_words, w_bytes);
            G_V48.cuMemcpyHtoD(dtgts, train_targets, t_bytes);
            if (use_proto) {
                if (G_V48.cuMemAlloc(&dcids, (size_t)n_train * sizeof(uint32_t)) != 0) {
                    gpu_active = 0;
                } else {
                    G_V48.cuMemcpyHtoD(dcids, train_class_ids, (size_t)n_train * sizeof(uint32_t));
                }
            }
            dm1 = d_params + off_m1 * sizeof(double);
            dm2 = d_params + off_m2 * sizeof(double);
            dm3 = d_params + off_m3 * sizeof(double);
            dm4 = d_params + off_m4 * sizeof(double);
            deq = d_params + off_eq * sizeof(double);
            dwh = d_params + off_wh * sizeof(double);
            dbh = d_params + off_bh * sizeof(double);
            dpr = use_proto ? (d_params + off_pr * sizeof(double)) : 0;
            dgm1 = d_grads + off_m1 * sizeof(double);
            dgm2 = d_grads + off_m2 * sizeof(double);
            dgm3 = d_grads + off_m3 * sizeof(double);
            dgm4 = d_grads + off_m4 * sizeof(double);
            dge = d_grads + off_eq * sizeof(double);
            dgw = d_grads + off_wh * sizeof(double);
            dgb = d_grads + off_bh * sizeof(double);
            dgpr = use_proto ? (d_grads + off_pr * sizeof(double)) : 0;
            dler = d_grads + off_ler * sizeof(double);
        }
    }

    double final_loss = 0.0, max_rest_err = 0.0, last_ortho = 0.0, last_eq = 0.0;
    unsigned int block = 128u;
    unsigned int grid = (n_train + block - 1u) / block;
    uint32_t p_nb = n_train, p_sl = max_len, p_nt = n_tokens, p_dh = d_half, p_ns = n_slots, p_nc = n_classes;
    double p_pw = use_proto ? proto_weight : 0.0, p_ts = tape_std;
    uint32_t eq_warmup = (epochs > 300u) ? 180u : (epochs / 4u);

    /* Phase 1: Single-launch fused training epochs (1 HtoD + 1 Memset + 1 Launch + 1 DtoH!) */
    for (uint32_t ep = 1u; ep <= epochs; ++ep) {
        for (size_t k = 0; k < total_m; ++k) {
            m1[k] = 3.0 * tanh(s1[k]); m2[k] = 3.0 * tanh(s2[k]);
            m3[k] = 3.0 * tanh(s3[k]); m4[k] = 3.0 * tanh(s4[k]);
        }
        for (uint32_t j = 0; j < d_tot; ++j) eq[j] = _q16(e_init[j]);
        memcpy(hp_wh, w_head, wh_bytes);
        memcpy(hp_bh, b_head, bh_bytes);
        uint64_t ep_seed = _sm64(seed ^ ((uint64_t)ep * 0xD1B54A32D192ED03ULL));

        double ep_loss = 0.0, ep_err = 0.0;
        if (gpu_active) {
            G_V48.cuMemcpyHtoD(d_params, h_params, param_bytes);
            G_V48.cuMemsetD8(d_grads, 0, grad_bytes);
            void *args[29] = {
                &dm1, &dm2, &dm3, &dm4, &deq, &dwh, &dbh,
                &dwords, &dtgts, &dcids, &dpr, &dgpr,
                &dgm1, &dgm2, &dgm3, &dgm4, &dge, &dgw, &dgb, &dler,
                &p_nb, &p_sl, &p_nt, &p_dh, &p_ns, &p_nc,
                &p_pw, &p_ts, &ep_seed
            };
            G_V48.cuLaunchKernel(G_V48.fn_fused_ce, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, args, NULL);
            G_V48.cuCtxSynchronize();
            G_V48.cuMemcpyDtoH(h_grads, d_grads, grad_bytes);
            ep_loss = h_ler[0];
            ep_err = h_ler[1];
            if (yield_us > 0u && (ep & 63u) == 0u) _sleep_us(yield_us);
        } else {
            _v48_cpu_fused_ce_o1_step(
                m1, m2, m3, m4, eq, w_head, b_head, padded_words, train_targets, train_class_ids,
                use_proto ? protos : NULL, use_proto ? gprotos : NULL,
                gm1, gm2, gm3, gm4, ge, gw, gb, &ep_loss, &ep_err,
                n_train, max_len, n_tokens, d_half, n_slots, n_classes, n_total_classes,
                p_pw, tape_std, ep_seed, n_threads
            );
        }
        final_loss = ep_loss;
        if (ep_err > max_rest_err) max_rest_err = ep_err;

        /* Ramp eq_weight smoothly AFTER CE separates the 120 S_5 classes (prevents R(g)->I collapse!) */
        double cur_eq_w = 0.0;
        if (n_eq_pairs > 0u && eq_weight > 0.0 && ep > eq_warmup) {
            double ramp = (double)(ep - eq_warmup) / (double)(eq_warmup > 0u ? eq_warmup : 1u);
            if (ramp > 1.0) ramp = 1.0;
            cur_eq_w = eq_weight * ramp;
        }
        if (ortho_weight > 0.0 || cur_eq_w > 0.0) {
            _v48_accum_ortho_eq_omp(
                m1, m2, m3, m4, n_tokens, d_half, ortho_weight,
                eq_word_a, eq_len_a, eq_word_b, eq_len_b, n_eq_pairs, eq_max_len, cur_eq_w,
                n_threads, gm1, gm2, gm3, gm4, &last_ortho, &last_eq
            );
        }

        double gnorm2 = 0.0;
        for (size_t k = 0; k < total_m; ++k) {
            gs1[k] = gm1[k] * (3.0 - (m1[k] * m1[k]) / 3.0);
            gs2[k] = gm2[k] * (3.0 - (m2[k] * m2[k]) / 3.0);
            gs3[k] = gm3[k] * (3.0 - (m3[k] * m3[k]) / 3.0);
            gs4[k] = gm4[k] * (3.0 - (m4[k] * m4[k]) / 3.0);
            gnorm2 += gs1[k]*gs1[k] + gs2[k]*gs2[k] + gs3[k]*gs3[k] + gs4[k]*gs4[k];
        }
        for (uint32_t j = 0; j < d_tot; ++j) gnorm2 += ge[j] * ge[j];
        for (size_t k = 0; k < (size_t)n_out * d_tot; ++k) gnorm2 += gw[k] * gw[k];
        for (uint32_t j = 0; j < n_out; ++j) gnorm2 += gb[j] * gb[j];
        double gnorm = sqrt(gnorm2);
        if (gnorm > 2.5) {
            double sc = 2.5 / gnorm;
            for (size_t k = 0; k < total_m; ++k) { gs1[k]*=sc; gs2[k]*=sc; gs3[k]*=sc; gs4[k]*=sc; }
            for (uint32_t j = 0; j < d_tot; ++j) ge[j] *= sc;
            for (size_t k = 0; k < (size_t)n_out * d_tot; ++k) gw[k] *= sc;
            for (uint32_t j = 0; j < n_out; ++j) gb[j] *= sc;
        }

        double bc1 = 1.0 - pow(0.9, (double)ep);
        double bc2 = 1.0 - pow(0.999, (double)ep);
        double prog = (double)ep / (double)(epochs > 0u ? epochs : 1u);
        double cur_lr = lr * (0.01 + 0.99 * 0.5 * (1.0 + cos(3.141592653589793 * prog)));
        _v48_adam_step(s1, gs1, &a_s1, cur_lr, bc1, bc2);
        _v48_adam_step(s2, gs2, &a_s2, cur_lr, bc1, bc2);
        _v48_adam_step(s3, gs3, &a_s3, cur_lr, bc1, bc2);
        _v48_adam_step(s4, gs4, &a_s4, cur_lr, bc1, bc2);
        _v48_adam_step(e_init, ge, &a_e, cur_lr, bc1, bc2);
        _v48_adam_step(w_head, gw, &a_w, cur_lr, bc1, bc2);
        _v48_adam_step(b_head, gb, &a_b, cur_lr, bc1, bc2);
        if (use_proto) _v48_adam_step(protos, gprotos, &a_pr, cur_lr, bc1, bc2);
    }

    /* Phase 2: Gentle Precision Continuous Group Polish (< 1e-6 ortho & eq err -> L=256..1024!) */
    if (polish_steps > 0u && n_eq_pairs > 0u && eq_weight > 0.0) {
        memset(a_s1.m, 0, total_m * sizeof(double)); memset(a_s1.v, 0, total_m * sizeof(double));
        memset(a_s2.m, 0, total_m * sizeof(double)); memset(a_s2.v, 0, total_m * sizeof(double));
        memset(a_s3.m, 0, total_m * sizeof(double)); memset(a_s3.v, 0, total_m * sizeof(double));
        memset(a_s4.m, 0, total_m * sizeof(double)); memset(a_s4.v, 0, total_m * sizeof(double));
        double p_lr0 = 0.008;
        for (uint32_t ps = 1u; ps <= polish_steps; ++ps) {
            for (size_t k = 0; k < total_m; ++k) {
                m1[k] = 3.0 * tanh(s1[k]); m2[k] = 3.0 * tanh(s2[k]);
                m3[k] = 3.0 * tanh(s3[k]); m4[k] = 3.0 * tanh(s4[k]);
            }
            memset(gm1, 0, m_bytes); memset(gm2, 0, m_bytes);
            memset(gm3, 0, m_bytes); memset(gm4, 0, m_bytes);
            _v48_accum_ortho_eq_omp(
                m1, m2, m3, m4, n_tokens, d_half, ortho_weight > 0.0 ? ortho_weight : 2.0,
                eq_word_a, eq_len_a, eq_word_b, eq_len_b, n_eq_pairs, eq_max_len, eq_weight,
                n_threads, gm1, gm2, gm3, gm4, &last_ortho, &last_eq
            );
            for (size_t k = 0; k < total_m; ++k) {
                gs1[k] = gm1[k] * (3.0 - (m1[k] * m1[k]) / 3.0);
                gs2[k] = gm2[k] * (3.0 - (m2[k] * m2[k]) / 3.0);
                gs3[k] = gm3[k] * (3.0 - (m3[k] * m3[k]) / 3.0);
                gs4[k] = gm4[k] * (3.0 - (m4[k] * m4[k]) / 3.0);
            }
            double bc1 = 1.0 - pow(0.9, (double)ps);
            double bc2 = 1.0 - pow(0.999, (double)ps);
            double prog = (double)ps / (double)polish_steps;
            double clr = p_lr0 * (0.001 + 0.999 * 0.5 * (1.0 + cos(3.141592653589793 * prog)));
            _v48_adam_step(s1, gs1, &a_s1, clr, bc1, bc2);
            _v48_adam_step(s2, gs2, &a_s2, clr, bc1, bc2);
            _v48_adam_step(s3, gs3, &a_s3, clr, bc1, bc2);
            _v48_adam_step(s4, gs4, &a_s4, clr, bc1, bc2);
            if (last_ortho < 1e-7 && last_eq < 1e-7) break;
        }
        /* Fast 60-step linear head re-sync on the <1e-6 polished generators */
        for (size_t k = 0; k < total_m; ++k) {
            m1[k] = 3.0 * tanh(s1[k]); m2[k] = 3.0 * tanh(s2[k]);
            m3[k] = 3.0 * tanh(s3[k]); m4[k] = 3.0 * tanh(s4[k]);
        }
        memset(a_w.m, 0, (size_t)n_out * d_tot * sizeof(double)); memset(a_w.v, 0, (size_t)n_out * d_tot * sizeof(double));
        memset(a_b.m, 0, (size_t)n_out * sizeof(double)); memset(a_b.v, 0, (size_t)n_out * sizeof(double));
        for (uint32_t hr = 1u; hr <= 60u; ++hr) {
            for (uint32_t j = 0; j < d_tot; ++j) eq[j] = _q16(e_init[j]);
            memcpy(hp_wh, w_head, wh_bytes);
            memcpy(hp_bh, b_head, bh_bytes);
            uint64_t ep_seed = _sm64(seed ^ ((uint64_t)(epochs + hr) * 0x9E3779B97F4A7C15ULL));
            double hl = 0.0, he = 0.0;
            if (gpu_active) {
                G_V48.cuMemcpyHtoD(d_params, h_params, param_bytes);
                G_V48.cuMemsetD8(d_grads, 0, grad_bytes);
                double zero_pw = 0.0;
                void *args[29] = {
                    &dm1, &dm2, &dm3, &dm4, &deq, &dwh, &dbh,
                    &dwords, &dtgts, &dcids, &dpr, &dgpr,
                    &dgm1, &dgm2, &dgm3, &dgm4, &dge, &dgw, &dgb, &dler,
                    &p_nb, &p_sl, &p_nt, &p_dh, &p_ns, &p_nc,
                    &zero_pw, &p_ts, &ep_seed
                };
                G_V48.cuLaunchKernel(G_V48.fn_fused_ce, grid, 1u, 1u, block, 1u, 1u, 0u, NULL, args, NULL);
                G_V48.cuCtxSynchronize();
                G_V48.cuMemcpyDtoH(h_grads, d_grads, grad_bytes);
                hl = h_ler[0]; he = h_ler[1];
            } else {
                _v48_cpu_fused_ce_o1_step(
                    m1, m2, m3, m4, eq, w_head, b_head, padded_words, train_targets, NULL,
                    NULL, NULL, gm1, gm2, gm3, gm4, ge, gw, gb, &hl, &he,
                    n_train, max_len, n_tokens, d_half, n_slots, n_classes, 0u,
                    0.0, tape_std, ep_seed, n_threads
                );
            }
            final_loss = hl;
            if (he > max_rest_err) max_rest_err = he;
            double bc1 = 1.0 - pow(0.9, (double)hr), bc2 = 1.0 - pow(0.999, (double)hr);
            _v48_adam_step(w_head, gw, &a_w, 0.005, bc1, bc2);
            _v48_adam_step(b_head, gb, &a_b, 0.005, bc1, bc2);
        }
    }

    if (d_params) G_V48.cuMemFree(d_params);
    if (d_grads) G_V48.cuMemFree(d_grads);
    if (dwords) G_V48.cuMemFree(dwords);
    if (dtgts) G_V48.cuMemFree(dtgts);
    if (dcids) G_V48.cuMemFree(dcids);

    free(padded_words); free(h_params); free(h_grads);
    free(gs1); free(gs2); free(gs3); free(gs4); free(adam_raw);

    if (out_final_loss) *out_final_loss = final_loss;
    if (out_ortho_err) *out_ortho_err = last_ortho;
    if (out_eq_err) *out_eq_err = last_eq;
    if (out_max_restore_err) *out_max_restore_err = max_rest_err;
    if (out_elapsed_ms) *out_elapsed_ms = _now_ms() - t0;
    return gpu_active ? 1 : 0;
}
