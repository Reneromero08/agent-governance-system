#ifndef POSEIDON_N9C_H
#define POSEIDON_N9C_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>
#include <immintrin.h>
#include <omp.h>

/* =========================================================================
 * Stage N9-C High-Performance Algebraic Cryptanalysis Header
 * Target: Frozen Exp 51 Poseidon1 over KoalaBear F_p
 *   p = 2^31 - 2^24 + 1 = 2130706433 = 127 * 2^24 + 1
 *   Primitive root g = 3, cubic S-box alpha = 3, inv3 = 1420470955
 *   Extension field F_{p^2} = F_p[u] / (u^2 - 3), width t = 16
 *
 * Upgrades over Stage N8-C:
 *   1. Exact Grassi et al. Sparse Partial-Round Equivalence (31 muls vs 256)
 *   2. AVX2 8-wide SIMD Montgomery Poseidon1 (fused-pair dot products + 1/2-row final MDS)
 *   3. Exact O(n log^2 n) Half-GCD Scalar Resultant
 *   4. OpenMP-parallel Radix-2 NTT up to 2^24 + Split-NTT Exact Interpolation
 *   5. Karatsuba fallback above 2^24 NTT for huge-degree CICO-1 root-finding
 * ========================================================================= */

#define KB_P          2130706433U
#define KB_P64        2130706433ULL
#define KB_INV3       1420470955U
#define KB_G          3U
#define KB_BETA       3U
#define KB_WIDTH      16
#define KB_MAX_ROUNDS 64

#define KB_MONT_R     33554430U
#define KB_MONT_R2    402124772U
#define KB_MONT_INV   2130706431U

static inline uint32_t kb_add(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return (s >= KB_P) ? (s - KB_P) : s;
}

static inline uint32_t kb_sub(uint32_t a, uint32_t b) {
    return (a >= b) ? (a - b) : (a + KB_P - b);
}

static inline uint32_t kb_neg(uint32_t a) {
    return (a == 0) ? 0 : (KB_P - a);
}

static inline uint32_t kb_mont_red(uint64_t x) {
    uint32_t m = (uint32_t)x * KB_MONT_INV;
    uint32_t t = (uint32_t)((x + (uint64_t)m * KB_P64) >> 32);
    return (t >= KB_P) ? (t - KB_P) : t;
}

static inline uint32_t kb_to_mont(uint32_t a) {
    return kb_mont_red((uint64_t)a * (uint64_t)KB_MONT_R2);
}

static inline uint32_t kb_mont_mul(uint32_t a, uint32_t b) {
    return kb_mont_red((uint64_t)a * (uint64_t)b);
}

static inline uint32_t kb_mul(uint32_t a, uint32_t b) {
    return kb_mont_mul(kb_to_mont(a), b);
}

static inline uint32_t kb_cube(uint32_t a) {
    uint32_t aR = kb_to_mont(a);
    uint32_t a2R = kb_mont_mul(aR, aR);
    return kb_mont_mul(a2R, a);
}

static inline uint32_t kb_pow(uint32_t base, uint64_t exp) {
    uint32_t resR = KB_MONT_R;
    uint32_t bR = kb_to_mont(base);
    while (exp > 0) {
        if (exp & 1ULL) resR = kb_mont_mul(resR, bR);
        bR = kb_mont_mul(bR, bR);
        exp >>= 1;
    }
    return kb_mont_red(resR);
}

static inline uint32_t kb_inv(uint32_t a) {
    int64_t t = 0, newt = 1;
    int64_t r = (int64_t)KB_P, newr = (int64_t)a;
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp_t = t - q * newt; t = newt; newt = tmp_t;
        int64_t tmp_r = r - q * newr; r = newr; newr = tmp_r;
    }
    if (t < 0) t += (int64_t)KB_P;
    return (uint32_t)t;
}

static inline uint32_t kb_cbrt(uint32_t a) {
    return kb_pow(a, KB_INV3);
}

/* F_{p^2} arithmetic (u^2 = 3) */
typedef struct {
    uint32_t c0;
    uint32_t c1;
} kb_fp2_t;

static inline kb_fp2_t fp2_add(kb_fp2_t a, kb_fp2_t b) {
    kb_fp2_t r = { kb_add(a.c0, b.c0), kb_add(a.c1, b.c1) };
    return r;
}

static inline kb_fp2_t fp2_mul(kb_fp2_t a, kb_fp2_t b) {
    uint32_t p0 = kb_mul(a.c0, b.c0);
    uint32_t p1 = kb_mul(a.c1, b.c1);
    uint32_t b1 = kb_add(kb_add(p1, p1), p1);
    uint32_t c0 = kb_add(p0, b1);
    uint32_t c1 = kb_add(kb_mul(a.c0, b.c1), kb_mul(a.c1, b.c0));
    kb_fp2_t r = { c0, c1 };
    return r;
}

static inline kb_fp2_t fp2_eval(const uint32_t coeffs[16], kb_fp2_t pt) {
    kb_fp2_t val = { coeffs[14], coeffs[15] };
    for (int j = 6; j >= 0; j--) {
        kb_fp2_t cj = { coeffs[2 * j], coeffs[2 * j + 1] };
        val = fp2_add(fp2_mul(val, pt), cj);
    }
    return val;
}

/* =========================================================================
 * Frozen 80-bit Grain LFSR + Cauchy MDS + Sparse Partial-Round Equivalence
 * ========================================================================= */
typedef struct {
    uint8_t state[80];
} grain_lfsr_t;

static inline void grain_put_msb(grain_lfsr_t *g, int offset, uint32_t val, int bits) {
    for (int i = 0; i < bits; i++) {
        g->state[offset + i] = (uint8_t)((val >> (bits - 1 - i)) & 1U);
    }
}

static inline uint8_t grain_clock(grain_lfsr_t *g) {
    uint8_t out = g->state[0];
    uint8_t fb = (uint8_t)(g->state[0] ^ g->state[13] ^ g->state[23] ^
                           g->state[38] ^ g->state[51] ^ g->state[62]);
    memmove(&g->state[0], &g->state[1], 79);
    g->state[79] = fb;
    return out;
}

static inline void grain_init(grain_lfsr_t *g, int rf, int rp) {
    memset(g->state, 0, sizeof(g->state));
    g->state[0] = 1; g->state[1] = 0; g->state[2] = 0;
    grain_put_msb(g, 3, 3U, 5);
    grain_put_msb(g, 8, 31U, 10);
    grain_put_msb(g, 18, 16U, 10);
    grain_put_msb(g, 28, (uint32_t)rf, 10);
    grain_put_msb(g, 38, (uint32_t)rp, 10);
    for (int i = 48; i < 80; i++) g->state[i] = 1;
    for (int i = 0; i < 160; i++) (void)grain_clock(g);
}

static inline uint32_t grain_field_element(grain_lfsr_t *g) {
    for (;;) {
        uint32_t val = 0;
        for (int i = 0; i < 31; i++) {
            val = (val << 1) | (uint32_t)grain_clock(g);
        }
        if (val < KB_P) return val;
    }
}

typedef struct {
    int rf;
    int rp;
    int total_rounds;
    uint32_t mds[16][16];
    uint32_t mds_R[16][16];
    uint32_t mds_inv[16][16];
    uint32_t rc[KB_MAX_ROUNDS][16];
    uint32_t rc_R[KB_MAX_ROUNDS][16];

    /* Exact Sparse Partial-Round Equivalence (Grassi et al. Appendix B) */
    int has_sparse;
    uint32_t m_pre[16][16];       /* M'_0 (applied right before PR0 if starting at PR0) */
    uint32_t m_pre_R[16][16];
    uint32_t m_fused[16][16];     /* M'_0 * M (replaces MDS of round half-1) */
    uint32_t m_fused_R[16][16];
    uint32_t sp_c0_R[KB_MAX_ROUNDS];
    uint32_t sp_m00_R[KB_MAX_ROUNDS];
    uint32_t sp_w_R[KB_MAX_ROUNDS][15];
    uint32_t sp_v_R[KB_MAX_ROUNDS][15];
    uint32_t rc_after_pr_R[16];   /* replaces rc[half + rp] in first final full round */
} poseidon_ctx_t;

static inline int mat_inv_n(int n, const uint32_t *M_in, uint32_t *inv_out) {
    uint32_t A[16][32];
    assert(n >= 1 && n <= 16);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            A[i][j] = M_in[i * n + j];
            A[i][n + j] = (i == j) ? 1U : 0U;
        }
    }
    for (int col = 0; col < n; col++) {
        int piv = -1;
        for (int r = col; r < n; r++) {
            if (A[r][col] != 0) { piv = r; break; }
        }
        if (piv < 0) return -1;
        if (piv != col) {
            for (int c = 0; c < 2 * n; c++) {
                uint32_t t = A[col][c]; A[col][c] = A[piv][c]; A[piv][c] = t;
            }
        }
        uint32_t inv_p_R = kb_to_mont(kb_inv(A[col][col]));
        for (int c = 0; c < 2 * n; c++) A[col][c] = kb_mont_mul(A[col][c], inv_p_R);
        for (int r = 0; r < n; r++) {
            if (r != col && A[r][col] != 0) {
                uint32_t f_R = kb_to_mont(A[r][col]);
                for (int c = 0; c < 2 * n; c++) {
                    A[r][c] = kb_sub(A[r][c], kb_mont_mul(A[col][c], f_R));
                }
            }
        }
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            inv_out[i * n + j] = A[i][n + j];
    return 0;
}

static inline void poseidon_mds_mul_R(const uint32_t mds_R[16][16], const uint32_t in[16], uint32_t out[16]) {
    for (int r = 0; r < 16; r++) {
        const uint32_t *mr = mds_R[r];
        uint64_t s0 = (uint64_t)mr[0]  * in[0]  + (uint64_t)mr[1]  * in[1]
                    + (uint64_t)mr[2]  * in[2]  + (uint64_t)mr[3]  * in[3];
        uint64_t s1 = (uint64_t)mr[4]  * in[4]  + (uint64_t)mr[5]  * in[5]
                    + (uint64_t)mr[6]  * in[6]  + (uint64_t)mr[7]  * in[7];
        uint64_t s2 = (uint64_t)mr[8]  * in[8]  + (uint64_t)mr[9]  * in[9]
                    + (uint64_t)mr[10] * in[10] + (uint64_t)mr[11] * in[11];
        uint64_t s3 = (uint64_t)mr[12] * in[12] + (uint64_t)mr[13] * in[13]
                    + (uint64_t)mr[14] * in[14] + (uint64_t)mr[15] * in[15];
        __uint128_t tot = (__uint128_t)s0 + s1 + s2 + s3;
        uint64_t hi = (uint64_t)(tot >> 32);
        uint32_t lo_red = kb_mont_red((uint64_t)(uint32_t)tot);
        uint64_t hi_red = (hi & 0x7FFFFFFFULL) + (hi >> 31) * 16777215ULL;
        uint32_t hi_mod = (hi_red >= KB_P64) ? (uint32_t)(hi_red - KB_P64) : (uint32_t)hi_red;
        if (hi_mod >= KB_P) hi_mod -= KB_P;
        out[r] = kb_add(hi_mod, lo_red);
    }
}

static inline void poseidon_init_sparse(poseidon_ctx_t *ctx) {
    int half = ctx->rf / 2;
    int rp = ctx->rp;
    ctx->has_sparse = 0;
    if (rp <= 0) return;

    /* 1. Forward constant pushing across partial rounds (lanes 1..15 -> lane 0 + post-PR constant) */
    uint32_t c_mod[KB_MAX_ROUNDS][16];
    for (int j = 0; j < rp; j++) memcpy(c_mod[j], ctx->rc[half + j], 16 * sizeof(uint32_t));
    uint32_t c_after[16] = {0};
    for (int j = 0; j < rp; j++) {
        uint32_t tail[16];
        tail[0] = 0;
        for (int k = 1; k < 16; k++) tail[k] = c_mod[j][k];
        uint32_t pushed[16];
        poseidon_mds_mul_R(ctx->mds_R, tail, pushed);
        ctx->sp_c0_R[j] = kb_to_mont(c_mod[j][0]);
        if (j + 1 < rp) {
            for (int k = 0; k < 16; k++) c_mod[j + 1][k] = kb_add(c_mod[j + 1][k], pushed[k]);
        } else {
            memcpy(c_after, pushed, 16 * sizeof(uint32_t));
        }
    }
    for (int k = 0; k < 16; k++) {
        ctx->rc_after_pr_R[k] = kb_to_mont(kb_add(ctx->rc[half + rp][k], c_after[k]));
    }

    /* 2. Backward sparse matrix factorization M_j = M''_j * M'_j */
    uint32_t M_cur[16][16];
    memcpy(M_cur, ctx->mds, sizeof(M_cur));
    uint32_t M_prime[16][16];
    for (int j = rp - 1; j >= 0; j--) {
        uint32_t M_sub[15 * 15], M_sub_inv[15 * 15];
        for (int r = 0; r < 15; r++)
            for (int c = 0; c < 15; c++)
                M_sub[r * 15 + c] = M_cur[r + 1][c + 1];
        int ok = mat_inv_n(15, M_sub, M_sub_inv);
        assert(ok == 0);
        (void)ok;
        ctx->sp_m00_R[j] = kb_to_mont(M_cur[0][0]);
        for (int c = 0; c < 15; c++) {
            uint32_t s = 0;
            for (int k = 0; k < 15; k++) s = kb_add(s, kb_mul(M_cur[0][k + 1], M_sub_inv[k * 15 + c]));
            ctx->sp_w_R[j][c] = kb_to_mont(s);
            ctx->sp_v_R[j][c] = kb_to_mont(M_cur[c + 1][0]);
        }
        memset(M_prime, 0, sizeof(M_prime));
        M_prime[0][0] = 1U;
        for (int r = 0; r < 15; r++)
            for (int c = 0; c < 15; c++)
                M_prime[r + 1][c + 1] = M_sub[r * 15 + c];
        if (j > 0) {
            uint32_t M_next[16][16];
            for (int r = 0; r < 16; r++) {
                for (int c = 0; c < 16; c++) {
                    uint32_t s = 0;
                    for (int k = 0; k < 16; k++) s = kb_add(s, kb_mul(M_prime[r][k], ctx->mds[k][c]));
                    M_next[r][c] = s;
                }
            }
            memcpy(M_cur, M_next, sizeof(M_cur));
        }
    }
    memcpy(ctx->m_pre, M_prime, sizeof(M_prime));
    for (int r = 0; r < 16; r++) {
        for (int c = 0; c < 16; c++) {
            ctx->m_pre_R[r][c] = kb_to_mont(ctx->m_pre[r][c]);
            uint32_t s = 0;
            for (int k = 0; k < 16; k++) s = kb_add(s, kb_mul(M_prime[r][k], ctx->mds[k][c]));
            ctx->m_fused[r][c] = s;
            ctx->m_fused_R[r][c] = kb_to_mont(s);
        }
    }
    ctx->has_sparse = 1;
}

static inline void poseidon_init(poseidon_ctx_t *ctx, int rf, int rp) {
    assert(rf > 0 && (rf % 2 == 0) && rp >= 0 && (rf + rp) <= KB_MAX_ROUNDS);
    memset(ctx, 0, sizeof(*ctx));
    ctx->rf = rf;
    ctx->rp = rp;
    ctx->total_rounds = rf + rp;
    for (int r = 0; r < 16; r++) {
        for (int c = 0; c < 16; c++) {
            int64_t diff = (int64_t)r - 16 - (int64_t)c;
            uint32_t d = (uint32_t)((diff % (int64_t)KB_P + (int64_t)KB_P) % (int64_t)KB_P);
            ctx->mds[r][c] = kb_inv(d);
            ctx->mds_R[r][c] = kb_to_mont(ctx->mds[r][c]);
        }
    }
    int ok = mat_inv_n(16, &ctx->mds[0][0], &ctx->mds_inv[0][0]);
    assert(ok == 0);
    (void)ok;
    grain_lfsr_t g;
    grain_init(&g, rf, rp);
    for (int r = 0; r < ctx->total_rounds; r++) {
        for (int j = 0; j < 16; j++) {
            ctx->rc[r][j] = grain_field_element(&g);
            ctx->rc_R[r][j] = kb_to_mont(ctx->rc[r][j]);
        }
    }
    poseidon_init_sparse(ctx);
}

static inline void poseidon_full_round(const poseidon_ctx_t *ctx, int r, uint32_t st[16]) {
    uint32_t tmp[16];
    const uint32_t *c = ctx->rc[r];
    for (int j = 0; j < 16; j++) tmp[j] = kb_cube(kb_add(st[j], c[j]));
    poseidon_mds_mul_R(ctx->mds_R, tmp, st);
}

static inline void poseidon_partial_round(const poseidon_ctx_t *ctx, int r, uint32_t st[16]) {
    uint32_t tmp[16];
    const uint32_t *c = ctx->rc[r];
    tmp[0] = kb_cube(kb_add(st[0], c[0]));
    for (int j = 1; j < 16; j++) tmp[j] = kb_add(st[j], c[j]);
    poseidon_mds_mul_R(ctx->mds_R, tmp, st);
}

static inline void poseidon_perm(const poseidon_ctx_t *ctx, uint32_t st[16]) {
    int half = ctx->rf / 2;
    int r = 0;
    for (int i = 0; i < half; i++, r++) poseidon_full_round(ctx, r, st);
    for (int i = 0; i < ctx->rp; i++, r++) poseidon_partial_round(ctx, r, st);
    for (int i = 0; i < half; i++, r++) poseidon_full_round(ctx, r, st);
}

static inline void poseidon_perm_from(const poseidon_ctx_t *ctx, int start_round, uint32_t st[16]) {
    int half = ctx->rf / 2;
    int p_end = half + ctx->rp;
    for (int r = start_round; r < ctx->total_rounds; r++) {
        if (r < half || r >= p_end) poseidon_full_round(ctx, r, st);
        else poseidon_partial_round(ctx, r, st);
    }
}

static inline void poseidon_comp_hash(const poseidon_ctx_t *ctx, const uint32_t in[16], uint32_t out[16]) {
    memcpy(out, in, 16 * sizeof(uint32_t));
    poseidon_perm(ctx, out);
    for (int j = 0; j < 16; j++) out[j] = kb_add(out[j], in[j]);
}

static inline int zerotest_verify(const poseidon_ctx_t *ctx, const uint32_t coeffs[16],
                                  int *deg_out, kb_fp2_t *root_out, kb_fp2_t *res_out) {
    int deg = -1;
    for (int j = 7; j >= 0; j--) {
        if (coeffs[2 * j] != 0 || coeffs[2 * j + 1] != 0) { deg = j; break; }
    }
    uint32_t h[16];
    poseidon_comp_hash(ctx, coeffs, h);
    kb_fp2_t root = { h[0], h[1] };
    kb_fp2_t res = fp2_eval(coeffs, root);
    if (deg_out) *deg_out = deg;
    if (root_out) *root_out = root;
    if (res_out) *res_out = res;
    return (deg >= 1 && deg <= 7 && res.c0 == 0 && res.c1 == 0) ? 1 : 0;
}

/* =========================================================================
 * AVX2 8-Wide SIMD Montgomery Poseidon1 (with Exact Sparse Partial Rounds!)
 * All internal state vectors are in Montgomery form [0, P).
 * ========================================================================= */
static inline __m256i kb_add_v(__m256i a, __m256i b, __m256i vP) {
    __m256i s = _mm256_add_epi32(a, b);
    return _mm256_min_epu32(s, _mm256_sub_epi32(s, vP));
}

static inline __m256i kb_sub_v(__m256i a, __m256i b, __m256i vP) {
    __m256i d = _mm256_sub_epi32(a, b);
    return _mm256_min_epu32(d, _mm256_add_epi32(d, vP));
}

/* Reduces 4 uint64_t values (< 2 * P^2) in Montgomery form to 4 canonical uint32_t in even lanes */
static inline __m256i kb_mont_red4_v(__m256i x, __m256i vP, __m256i vInv) {
    __m256i m = _mm256_mul_epu32(x, vInv);
    __m256i mp = _mm256_mul_epu32(m, vP);
    __m256i t = _mm256_srli_epi64(_mm256_add_epi64(x, mp), 32);
    return _mm256_min_epu32(t, _mm256_sub_epi32(t, vP));
}

static inline __m256i kb_mont_mul_v(__m256i a, __m256i b, __m256i vP, __m256i vInv) {
    __m256i pe = _mm256_mul_epu32(a, b);
    __m256i po = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32));
    __m256i re = kb_mont_red4_v(pe, vP, vInv);
    __m256i ro = kb_mont_red4_v(po, vP, vInv);
    return _mm256_or_si256(re, _mm256_slli_epi64(ro, 32));
}

/* Montgomery-form cube: aR -> (a^3)R in 2 mont_muls */
static inline __m256i kb_cube_mont_v(__m256i aR, __m256i vP, __m256i vInv) {
    __m256i a2R = kb_mont_mul_v(aR, aR, vP, vInv);
    return kb_mont_mul_v(a2R, aR, vP, vInv);
}

/* Fused 2-product Montgomery dot: a0*b0 + a1*b1 -> single reduction! */
static inline __m256i kb_mont_dot2_v(__m256i a0, __m256i b0, __m256i a1, __m256i b1,
                                     __m256i vP, __m256i vInv) {
    __m256i pe = _mm256_add_epi64(_mm256_mul_epu32(a0, b0), _mm256_mul_epu32(a1, b1));
    __m256i po = _mm256_add_epi64(
        _mm256_mul_epu32(_mm256_srli_epi64(a0, 32), _mm256_srli_epi64(b0, 32)),
        _mm256_mul_epu32(_mm256_srli_epi64(a1, 32), _mm256_srli_epi64(b1, 32))
    );
    __m256i re = kb_mont_red4_v(pe, vP, vInv);
    __m256i ro = kb_mont_red4_v(po, vP, vInv);
    return _mm256_or_si256(re, _mm256_slli_epi64(ro, 32));
}

/* Full 16-lane MDS matvec (only computes rows 0..nrows-1!) on 8 states in parallel (Mont form) */
static inline void poseidon_mds_v(const uint32_t M_R[16][16], const __m256i in[16],
                                  __m256i out[16], int nrows, __m256i vP, __m256i vInv) {
    for (int r = 0; r < nrows; r++) {
        const uint32_t *mr = M_R[r];
        __m256i acc = kb_mont_dot2_v(in[0], _mm256_set1_epi32((int)mr[0]),
                                     in[1], _mm256_set1_epi32((int)mr[1]), vP, vInv);
        for (int c = 2; c < 16; c += 2) {
            __m256i p = kb_mont_dot2_v(in[c],     _mm256_set1_epi32((int)mr[c]),
                                       in[c + 1], _mm256_set1_epi32((int)mr[c + 1]), vP, vInv);
            acc = kb_add_v(acc, p, vP);
        }
        out[r] = acc;
    }
}

/* High-speed AVX2 8-wide Poseidon tail from start_round (supports start_round <= half + rp).
 * Evaluates 8 states st[0..15] (in standard form, converted to Mont inside) and writes
 * output lanes 0..n_out-1 (n_out = 1 for CICO-1, 2 for Zero-Test, 16 for full perm) in standard form! */
static inline void poseidon_perm_from_avx2_8x(const poseidon_ctx_t *ctx, int start_round,
                                              __m256i st[16], int n_out) {
    const __m256i vP = _mm256_set1_epi32((int)KB_P);
    const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
    const __m256i vR2 = _mm256_set1_epi32((int)KB_MONT_R2);
    const __m256i vOne = _mm256_set1_epi32(1);

    for (int j = 0; j < 16; j++) st[j] = kb_mont_mul_v(st[j], vR2, vP, vInv);

    int half = ctx->rf / 2;
    int rp = ctx->rp;
    int p_end = half + rp;
    int r = start_round;

    /* 1. Initial full rounds (if any remain before partial rounds) */
    if (r < half) {
        while (r < half) {
            __m256i tmp[16];
            for (int j = 0; j < 16; j++) {
                __m256i x = kb_add_v(st[j], _mm256_set1_epi32((int)ctx->rc_R[r][j]), vP);
                tmp[j] = kb_cube_mont_v(x, vP, vInv);
            }
            /* If this is the last initial full round AND rp > 0, fuse M'_0 * M! */
            if (r == half - 1 && rp > 0 && ctx->has_sparse) {
                poseidon_mds_v(ctx->m_fused_R, tmp, st, 16, vP, vInv);
            } else {
                poseidon_mds_v(ctx->mds_R, tmp, st, 16, vP, vInv);
            }
            r++;
        }
    } else if (r == half && rp > 0 && ctx->has_sparse) {
        /* Started right at PR0: apply M'_0 once so sparse partial rounds apply! */
        __m256i tmp[16];
        memcpy(tmp, st, 16 * sizeof(__m256i));
        poseidon_mds_v(ctx->m_pre_R, tmp, st, 16, vP, vInv);
    }

    /* 2. Partial rounds */
    if (r == half && rp > 0 && ctx->has_sparse) {
        /* Ultra-fast exact sparse partial rounds (31 muls/round)! */
        for (int j = 0; j < rp; j++) {
            __m256i x0 = kb_cube_mont_v(kb_add_v(st[0], _mm256_set1_epi32((int)ctx->sp_c0_R[j]), vP), vP, vInv);
            const uint32_t *wR = ctx->sp_w_R[j];
            const uint32_t *vR = ctx->sp_v_R[j];
            /* new0 = m00 * x0 + sum_{k=0}^{14} w[k] * st[k+1] (8 fused pairs!) */
            __m256i new0 = kb_mont_dot2_v(x0, _mm256_set1_epi32((int)ctx->sp_m00_R[j]),
                                          st[1], _mm256_set1_epi32((int)wR[0]), vP, vInv);
            for (int k = 1; k < 15; k += 2) {
                __m256i p = kb_mont_dot2_v(st[k + 1], _mm256_set1_epi32((int)wR[k]),
                                           st[k + 2], _mm256_set1_epi32((int)wR[k + 1]), vP, vInv);
                new0 = kb_add_v(new0, p, vP);
            }
            st[0] = new0;
            for (int k = 0; k < 15; k++) {
                st[k + 1] = kb_add_v(st[k + 1], kb_mont_mul_v(x0, _mm256_set1_epi32((int)vR[k]), vP, vInv), vP);
            }
        }
        r = p_end;
        /* First final full round uses rc_after_pr_R! */
        {
            __m256i tmp[16];
            for (int j = 0; j < 16; j++) {
                __m256i x = kb_add_v(st[j], _mm256_set1_epi32((int)ctx->rc_after_pr_R[j]), vP);
                tmp[j] = kb_cube_mont_v(x, vP, vInv);
            }
            int nrows = (r == ctx->total_rounds - 1) ? n_out : 16;
            poseidon_mds_v(ctx->mds_R, tmp, st, nrows, vP, vInv);
            r++;
        }
    } else {
        /* Fallback when start_round > half (e.g. RF=2 partial-round affine bypass): dense partial rounds */
        while (r < p_end) {
            __m256i tmp[16];
            tmp[0] = kb_cube_mont_v(kb_add_v(st[0], _mm256_set1_epi32((int)ctx->rc_R[r][0]), vP), vP, vInv);
            for (int j = 1; j < 16; j++) {
                tmp[j] = kb_add_v(st[j], _mm256_set1_epi32((int)ctx->rc_R[r][j]), vP);
            }
            poseidon_mds_v(ctx->mds_R, tmp, st, 16, vP, vInv);
            r++;
        }
    }

    /* 3. Remaining final full rounds (last round computes ONLY n_out rows!) */
    while (r < ctx->total_rounds) {
        __m256i tmp[16];
        for (int j = 0; j < 16; j++) {
            __m256i x = kb_add_v(st[j], _mm256_set1_epi32((int)ctx->rc_R[r][j]), vP);
            tmp[j] = kb_cube_mont_v(x, vP, vInv);
        }
        int nrows = (r == ctx->total_rounds - 1) ? n_out : 16;
        poseidon_mds_v(ctx->mds_R, tmp, st, nrows, vP, vInv);
        r++;
    }

    /* Convert requested output lanes from Montgomery form back to standard [0, P) */
    for (int j = 0; j < n_out; j++) {
        st[j] = kb_mont_mul_v(st[j], vOne, vP, vInv);
    }
}

/* =========================================================================
 * OpenMP-Parallel Precomputed Montgomery Radix-2 NTT (up to 2^24!)
 * Lazy allocation up to requested max_log. Thread-safe after kb_ntt_init().
 * ========================================================================= */
#define KB_NTT_MAX_LOG 24
static uint32_t *kb_ntt_fwd_R[KB_NTT_MAX_LOG + 1] = {0};
static uint32_t *kb_ntt_inv_R[KB_NTT_MAX_LOG + 1] = {0};
static int kb_ntt_initialized_log = 0;

static inline void kb_ntt_init(int max_log) {
    assert(max_log >= 1 && max_log <= KB_NTT_MAX_LOG);
    if (max_log <= kb_ntt_initialized_log) return;
    for (int lg = kb_ntt_initialized_log + 1; lg <= max_log; lg++) {
        size_t len = (size_t)1ULL << lg;
        size_t half = len >> 1;
        kb_ntt_fwd_R[lg] = (uint32_t *)malloc(half * sizeof(uint32_t));
        kb_ntt_inv_R[lg] = (uint32_t *)malloc(half * sizeof(uint32_t));
        assert(kb_ntt_fwd_R[lg] && kb_ntt_inv_R[lg]);
        uint32_t w_fwd = kb_pow(KB_G, (uint64_t)(KB_P - 1) / (uint64_t)len);
        uint32_t w_inv = kb_inv(w_fwd);
        uint32_t w_fwd_R = kb_to_mont(w_fwd);
        uint32_t w_inv_R = kb_to_mont(w_inv);
        uint32_t cur_f = KB_MONT_R;
        uint32_t cur_i = KB_MONT_R;
        for (size_t k = 0; k < half; k++) {
            kb_ntt_fwd_R[lg][k] = cur_f;
            kb_ntt_inv_R[lg][k] = cur_i;
            cur_f = kb_mont_mul(cur_f, w_fwd_R);
            cur_i = kb_mont_mul(cur_i, w_inv_R);
        }
    }
    kb_ntt_initialized_log = max_log;
}

/* Single-threaded AVX2-accelerated NTT (safe to call from inside OpenMP parallel regions!) */
static inline void kb_ntt_inplace_seq(uint32_t *a, size_t n, int invert) {
    if (n <= 1) return;
    int log_n = 0;
    while (((size_t)1ULL << log_n) < n) log_n++;
    assert(((size_t)1ULL << log_n) == n && log_n <= kb_ntt_initialized_log);

    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { uint32_t tmp = a[i]; a[i] = a[j]; a[j] = tmp; }
    }
    const __m256i vP = _mm256_set1_epi32((int)KB_P);
    const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
    for (int lg = 1; lg <= log_n; lg++) {
        size_t len = (size_t)1ULL << lg;
        size_t half = len >> 1;
        const uint32_t *wtab = invert ? kb_ntt_inv_R[lg] : kb_ntt_fwd_R[lg];
        if (half >= 8) {
            for (size_t i = 0; i < n; i += len) {
                uint32_t *a0 = a + i;
                uint32_t *a1 = a + i + half;
                for (size_t k = 0; k < half; k += 8) {
                    __m256i u = _mm256_loadu_si256((const __m256i *)(a0 + k));
                    __m256i v = kb_mont_mul_v(
                        _mm256_loadu_si256((const __m256i *)(a1 + k)),
                        _mm256_loadu_si256((const __m256i *)(wtab + k)), vP, vInv);
                    _mm256_storeu_si256((__m256i *)(a0 + k), kb_add_v(u, v, vP));
                    _mm256_storeu_si256((__m256i *)(a1 + k), kb_sub_v(u, v, vP));
                }
            }
        } else {
            for (size_t i = 0; i < n; i += len) {
                uint32_t *a0 = a + i;
                uint32_t *a1 = a + i + half;
                for (size_t k = 0; k < half; k++) {
                    uint32_t u = a0[k];
                    uint32_t v = kb_mont_mul(a1[k], wtab[k]);
                    a0[k] = kb_add(u, v);
                    a1[k] = kb_sub(u, v);
                }
            }
        }
    }
    if (invert) {
        uint32_t inv_n_R = kb_to_mont(kb_inv((uint32_t)n));
        __m256i vInvN = _mm256_set1_epi32((int)inv_n_R);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(a + i));
            _mm256_storeu_si256((__m256i *)(a + i), kb_mont_mul_v(v, vInvN, vP, vInv));
        }
        for (; i < n; i++) a[i] = kb_mont_mul(a[i], inv_n_R);
    }
}

/* OpenMP-parallel AVX2 NTT when called from outside a parallel region and n >= 65536 */
static inline void kb_ntt_inplace(uint32_t *a, size_t n, int invert) {
    if (n < 65536 || omp_in_parallel()) {
        kb_ntt_inplace_seq(a, n, invert);
        return;
    }
    int log_n = 0;
    while (((size_t)1ULL << log_n) < n) log_n++;
    assert(((size_t)1ULL << log_n) == n && log_n <= kb_ntt_initialized_log);

    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { uint32_t tmp = a[i]; a[i] = a[j]; a[j] = tmp; }
    }
    for (int lg = 1; lg <= log_n; lg++) {
        size_t len = (size_t)1ULL << lg;
        size_t half = len >> 1;
        const uint32_t *wtab = invert ? kb_ntt_inv_R[lg] : kb_ntt_fwd_R[lg];
        if (n / len >= 8) {
            #pragma omp parallel for schedule(static)
            for (size_t i = 0; i < n; i += len) {
                const __m256i vP = _mm256_set1_epi32((int)KB_P);
                const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
                uint32_t *a0 = a + i;
                uint32_t *a1 = a + i + half;
                if (half >= 8) {
                    for (size_t k = 0; k < half; k += 8) {
                        __m256i u = _mm256_loadu_si256((const __m256i *)(a0 + k));
                        __m256i v = kb_mont_mul_v(
                            _mm256_loadu_si256((const __m256i *)(a1 + k)),
                            _mm256_loadu_si256((const __m256i *)(wtab + k)), vP, vInv);
                        _mm256_storeu_si256((__m256i *)(a0 + k), kb_add_v(u, v, vP));
                        _mm256_storeu_si256((__m256i *)(a1 + k), kb_sub_v(u, v, vP));
                    }
                } else {
                    for (size_t k = 0; k < half; k++) {
                        uint32_t u = a0[k];
                        uint32_t v = kb_mont_mul(a1[k], wtab[k]);
                        a0[k] = kb_add(u, v);
                        a1[k] = kb_sub(u, v);
                    }
                }
            }
        } else {
            for (size_t i = 0; i < n; i += len) {
                uint32_t *a0 = a + i;
                uint32_t *a1 = a + i + half;
                #pragma omp parallel for schedule(static)
                for (size_t k = 0; k < half; k += 8) {
                    const __m256i vP = _mm256_set1_epi32((int)KB_P);
                    const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
                    __m256i u = _mm256_loadu_si256((const __m256i *)(a0 + k));
                    __m256i v = kb_mont_mul_v(
                        _mm256_loadu_si256((const __m256i *)(a1 + k)),
                        _mm256_loadu_si256((const __m256i *)(wtab + k)), vP, vInv);
                    _mm256_storeu_si256((__m256i *)(a0 + k), kb_add_v(u, v, vP));
                    _mm256_storeu_si256((__m256i *)(a1 + k), kb_sub_v(u, v, vP));
                }
            }
        }
    }
    if (invert) {
        uint32_t inv_n_R = kb_to_mont(kb_inv((uint32_t)n));
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i += 8) {
            const __m256i vP = _mm256_set1_epi32((int)KB_P);
            const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
            const __m256i vInvN = _mm256_set1_epi32((int)inv_n_R);
            __m256i v = _mm256_loadu_si256((const __m256i *)(a + i));
            _mm256_storeu_si256((__m256i *)(a + i), kb_mont_mul_v(v, vInvN, vP, vInv));
        }
    }
}

/* =========================================================================
 * Exact Split-NTT Interpolation for P(x) of degree < M + NK (NK | M, both pow2)
 *   - vals_M[i]  = P(omega_M^i)           for i = 0..M-1
 *   - vals_K[j]  = P(coset * omega_NK^j)  for j = 0..NK-1 (coset^M != 1)
 * Writes exact polynomial coefficients to out[0..M+NK-1], returns trimmed length.
 * ========================================================================= */
static inline size_t split_ntt_interpolate(uint32_t *vals_M, size_t M,
                                           uint32_t *vals_K, size_t NK,
                                           uint32_t coset, uint32_t *out) {
    assert(NK > 0 && NK <= M && (M % NK == 0));
    /* 1. R0(x) = P(x) mod (x^M - 1) via size-M INTT */
    kb_ntt_inplace(vals_M, M, 1);

    /* 2. Evaluate R0(coset * omega_NK^j) via folding mod (x^NK - coset^NK) + size-NK NTT */
    uint32_t c_NK = kb_pow(coset, (uint64_t)NK);
    uint32_t c_NK_R = kb_to_mont(c_NK);
    uint32_t *r0_fold = (uint32_t *)calloc(NK, sizeof(uint32_t));
    assert(r0_fold);
    /* Folding: R0(x) = sum_{b=0}^{M/NK - 1} block_b(x) * x^{b * NK} -> sum block_b(x) * (c^NK)^b */
    uint32_t pow_cNK = 1U;
    for (size_t b = 0; b < M; b += NK) {
        uint32_t pR = kb_to_mont(pow_cNK);
        for (size_t j = 0; j < NK; j++) {
            r0_fold[j] = kb_add(r0_fold[j], kb_mont_mul(vals_M[b + j], pR));
        }
        pow_cNK = kb_mont_mul(pow_cNK, c_NK_R);
    }
    /* Scale coeff j by coset^j, then forward NTT -> R0(coset * omega_NK^j) */
    uint32_t c_R = kb_to_mont(coset);
    uint32_t cur = 1U;
    for (size_t j = 0; j < NK; j++) {
        r0_fold[j] = kb_mul(r0_fold[j], cur);
        cur = kb_mont_mul(cur, c_R);
    }
    kb_ntt_inplace(r0_fold, NK, 0);

    /* 3. Q(coset * omega_NK^j) = (vals_K[j] - R0(coset * omega_NK^j)) / (coset^M - 1) */
    uint32_t c_M = kb_pow(coset, (uint64_t)M);
    uint32_t inv_denom_R = kb_to_mont(kb_inv(kb_sub(c_M, 1U)));
    for (size_t j = 0; j < NK; j++) {
        vals_K[j] = kb_mont_mul(kb_sub(vals_K[j], r0_fold[j]), inv_denom_R);
    }
    free(r0_fold);

    /* 4. Size-NK INTT + unscale by coset^{-j} -> Q(x) */
    kb_ntt_inplace(vals_K, NK, 1);
    uint32_t inv_c_R = kb_to_mont(kb_inv(coset));
    cur = 1U;
    for (size_t j = 0; j < NK; j++) {
        vals_K[j] = kb_mul(vals_K[j], cur);
        cur = kb_mont_mul(cur, inv_c_R);
    }

    /* 5. P(x) = R0(x) + Q(x) * (x^M - 1) */
    for (size_t i = 0; i < NK; i++) out[i] = kb_sub(vals_M[i], vals_K[i]);
    for (size_t i = NK; i < M; i++) out[i] = vals_M[i];
    for (size_t i = 0; i < NK; i++) out[M + i] = vals_K[i];

    size_t n = M + NK;
    while (n > 0 && out[n - 1] == 0) n--;
    return n;
}

/* =========================================================================
 * Fast Univariate Polynomial Arithmetic over KoalaBear F_p
 * ========================================================================= */
static inline size_t poly_trim(const uint32_t *a, size_t na) {
    while (na > 0 && a[na - 1] == 0) na--;
    return na;
}

static inline size_t next_pow2(size_t x) {
    size_t n = 1;
    while (n < x) n <<= 1;
    return n;
}

static inline uint32_t poly_eval(const uint32_t *a, size_t na, uint32_t x) {
    uint32_t xR = kb_to_mont(x);
    uint32_t r = 0;
    for (size_t i = na; i > 0; i--) {
        r = kb_add(kb_mont_mul(r, xR), a[i - 1]);
    }
    return r;
}

/* Forward declaration for Karatsuba fallback when na + nb - 1 > 2^24 */
static inline size_t poly_mul(const uint32_t *a, size_t na, const uint32_t *b, size_t nb, uint32_t *out);

static inline size_t poly_mul_karatsuba_split(const uint32_t *a, size_t na,
                                              const uint32_t *b, size_t nb, uint32_t *out) {
    size_t m = ((na > nb) ? na : nb) / 2;
    size_t na0 = (na < m) ? na : m;
    size_t na1 = (na > m) ? (na - m) : 0;
    size_t nb0 = (nb < m) ? nb : m;
    size_t nb1 = (nb > m) ? (nb - m) : 0;

    uint32_t *z0 = (uint32_t *)calloc(na0 + nb0 + 1, sizeof(uint32_t));
    uint32_t *z2 = (uint32_t *)calloc(na1 + nb1 + 1, sizeof(uint32_t));
    size_t sa_len = (na0 > na1) ? na0 : na1;
    size_t sb_len = (nb0 > nb1) ? nb0 : nb1;
    uint32_t *sa = (uint32_t *)calloc(sa_len, sizeof(uint32_t));
    uint32_t *sb = (uint32_t *)calloc(sb_len, sizeof(uint32_t));
    uint32_t *z1 = (uint32_t *)calloc(sa_len + sb_len + 1, sizeof(uint32_t));
    assert(z0 && z2 && sa && sb && z1);

    size_t nz0 = poly_mul(a, na0, b, nb0, z0);
    size_t nz2 = (na1 > 0 && nb1 > 0) ? poly_mul(a + m, na1, b + m, nb1, z2) : 0;
    for (size_t i = 0; i < sa_len; i++) {
        uint32_t v0 = (i < na0) ? a[i] : 0U;
        uint32_t v1 = (i < na1) ? a[m + i] : 0U;
        sa[i] = kb_add(v0, v1);
    }
    for (size_t i = 0; i < sb_len; i++) {
        uint32_t v0 = (i < nb0) ? b[i] : 0U;
        uint32_t v1 = (i < nb1) ? b[m + i] : 0U;
        sb[i] = kb_add(v0, v1);
    }
    size_t nz1 = poly_mul(sa, sa_len, sb, sb_len, z1);
    size_t nout = na + nb - 1;
    memset(out, 0, nout * sizeof(uint32_t));
    for (size_t i = 0; i < nz0; i++) out[i] = kb_add(out[i], z0[i]);
    for (size_t i = 0; i < nz2; i++) out[2 * m + i] = kb_add(out[2 * m + i], z2[i]);
    size_t mid_len = nz1;
    if (nz0 > mid_len) mid_len = nz0;
    if (nz2 > mid_len) mid_len = nz2;
    for (size_t i = 0; i < mid_len && (m + i) < nout; i++) {
        uint32_t v = (i < nz1) ? z1[i] : 0U;
        if (i < nz0) v = kb_sub(v, z0[i]);
        if (i < nz2) v = kb_sub(v, z2[i]);
        out[m + i] = kb_add(out[m + i], v);
    }
    free(z0); free(z2); free(sa); free(sb); free(z1);
    return poly_trim(out, nout);
}

static inline size_t poly_mul(const uint32_t *a, size_t na, const uint32_t *b, size_t nb, uint32_t *out) {
    na = poly_trim(a, na);
    nb = poly_trim(b, nb);
    if (na == 0 || nb == 0) return 0;
    size_t nout = na + nb - 1;
    if (na <= 64 || nb <= 64) {
        memset(out, 0, nout * sizeof(uint32_t));
        for (size_t i = 0; i < na; i++) {
            uint32_t ai = a[i];
            if (!ai) continue;
            uint32_t aiR = kb_to_mont(ai);
            for (size_t j = 0; j < nb; j++) {
                out[i + j] = kb_add(out[i + j], kb_mont_mul(b[j], aiR));
            }
        }
        return poly_trim(out, nout);
    }
    size_t max_ntt = (size_t)1ULL << kb_ntt_initialized_log;
    if (nout > max_ntt) {
        return poly_mul_karatsuba_split(a, na, b, nb, out);
    }
    size_t n = next_pow2(nout);
    uint32_t *fa = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint32_t *fb = (uint32_t *)calloc(n, sizeof(uint32_t));
    assert(fa && fb);
    memcpy(fa, a, na * sizeof(uint32_t));
    memcpy(fb, b, nb * sizeof(uint32_t));
    kb_ntt_inplace(fa, n, 0);
    kb_ntt_inplace(fb, n, 0);
    if (n >= 65536 && !omp_in_parallel()) {
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) fa[i] = kb_mul(fa[i], fb[i]);
    } else {
        for (size_t i = 0; i < n; i++) fa[i] = kb_mul(fa[i], fb[i]);
    }
    kb_ntt_inplace(fa, n, 1);
    memcpy(out, fa, nout * sizeof(uint32_t));
    free(fa);
    free(fb);
    return poly_trim(out, nout);
}

static inline void poly_inv_mod_xm(const uint32_t *f, size_t nf, size_t m, uint32_t *out) {
    assert(nf > 0 && f[0] != 0 && m > 0);
    uint32_t *g = (uint32_t *)calloc(m, sizeof(uint32_t));
    assert(g);
    g[0] = kb_inv(f[0]);
    for (size_t k = 1; k < m; k <<= 1) {
        size_t k2 = k << 1;
        if (k2 > m) k2 = m;
        size_t flen = (nf < k2) ? nf : k2;
        uint32_t *fg = (uint32_t *)calloc(flen + k + 1, sizeof(uint32_t));
        uint32_t *g2 = (uint32_t *)calloc(k2 + k + 1, sizeof(uint32_t));
        assert(fg && g2);
        size_t nfg = poly_mul(f, flen, g, k, fg);
        size_t tlen = (nfg < k2) ? nfg : k2;
        for (size_t i = 0; i < k2; i++) {
            uint32_t v = (i < tlen) ? fg[i] : 0U;
            fg[i] = (i == 0) ? kb_sub(2U, v) : kb_neg(v);
        }
        size_t ng2 = poly_mul(g, k, fg, k2, g2);
        size_t clen = (ng2 < k2) ? ng2 : k2;
        memset(g, 0, k2 * sizeof(uint32_t));
        memcpy(g, g2, clen * sizeof(uint32_t));
        free(fg); free(g2);
    }
    memcpy(out, g, m * sizeof(uint32_t));
    free(g);
}

typedef struct {
    uint32_t *f;
    size_t nf;
    uint32_t *inv_rev;
    size_t k_inv;
} poly_mod_ctx_t;

static inline void poly_mod_ctx_init(poly_mod_ctx_t *ctx, const uint32_t *f, size_t nf) {
    nf = poly_trim(f, nf);
    assert(nf >= 2);
    ctx->nf = nf;
    ctx->f = (uint32_t *)malloc(nf * sizeof(uint32_t));
    assert(ctx->f);
    memcpy(ctx->f, f, nf * sizeof(uint32_t));
    ctx->k_inv = nf;
    uint32_t *revf = (uint32_t *)malloc(nf * sizeof(uint32_t));
    ctx->inv_rev = (uint32_t *)malloc(nf * sizeof(uint32_t));
    assert(revf && ctx->inv_rev);
    for (size_t i = 0; i < nf; i++) revf[i] = f[nf - 1 - i];
    poly_inv_mod_xm(revf, nf, nf, ctx->inv_rev);
    free(revf);
}

static inline void poly_mod_ctx_free(poly_mod_ctx_t *ctx) {
    free(ctx->f); free(ctx->inv_rev);
    ctx->f = NULL; ctx->inv_rev = NULL; ctx->nf = 0;
}

static inline size_t poly_mod_fast(const uint32_t *a, size_t na, const poly_mod_ctx_t *ctx, uint32_t *rem) {
    na = poly_trim(a, na);
    size_t nf = ctx->nf;
    if (na < nf) {
        if (na > 0) memcpy(rem, a, na * sizeof(uint32_t));
        return na;
    }
    size_t nq = na - nf + 1;
    if (nf <= 64 || nq <= 64) {
        uint32_t *r = (uint32_t *)malloc(na * sizeof(uint32_t));
        assert(r);
        memcpy(r, a, na * sizeof(uint32_t));
        uint32_t inv_lc_R = kb_to_mont(kb_inv(ctx->f[nf - 1]));
        for (size_t i = na; i >= nf; i--) {
            uint32_t c = r[i - 1];
            if (c != 0) {
                uint32_t qR = kb_to_mont(kb_mont_mul(c, inv_lc_R));
                size_t base = i - nf;
                for (size_t j = 0; j < nf; j++) {
                    r[base + j] = kb_sub(r[base + j], kb_mont_mul(ctx->f[j], qR));
                }
            }
        }
        size_t nr = poly_trim(r, nf - 1);
        if (nr > 0) memcpy(rem, r, nr * sizeof(uint32_t));
        free(r);
        return nr;
    }
    assert(nq <= ctx->k_inv);
    uint32_t *reva = (uint32_t *)malloc(nq * sizeof(uint32_t));
    uint32_t *revq = (uint32_t *)malloc((2 * nq) * sizeof(uint32_t));
    uint32_t *q = (uint32_t *)malloc(nq * sizeof(uint32_t));
    uint32_t *qf = (uint32_t *)malloc((na + 1) * sizeof(uint32_t));
    assert(reva && revq && q && qf);
    for (size_t i = 0; i < nq; i++) reva[i] = a[na - 1 - i];
    size_t nrevq = poly_mul(reva, nq, ctx->inv_rev, nq, revq);
    for (size_t i = 0; i < nq; i++) {
        size_t idx = nq - 1 - i;
        q[i] = (idx < nrevq) ? revq[idx] : 0U;
    }
    size_t nqf = poly_mul(q, nq, ctx->f, nf, qf);
    size_t nr = nf - 1;
    for (size_t i = 0; i < nr; i++) {
        uint32_t av = (i < na) ? a[i] : 0U;
        uint32_t qfv = (i < nqf) ? qf[i] : 0U;
        rem[i] = kb_sub(av, qfv);
    }
    nr = poly_trim(rem, nr);
    free(reva); free(revq); free(q); free(qf);
    return nr;
}

static inline void poly_divmod(const uint32_t *a, size_t na, const uint32_t *b, size_t nb,
                               uint32_t *q_out, size_t *nq_out, uint32_t *r_out, size_t *nr_out) {
    na = poly_trim(a, na);
    nb = poly_trim(b, nb);
    assert(nb > 0);
    if (na < nb) {
        if (nq_out) *nq_out = 0;
        if (r_out && na > 0) memcpy(r_out, a, na * sizeof(uint32_t));
        if (nr_out) *nr_out = na;
        return;
    }
    size_t nq = na - nb + 1;
    if (nb <= 64 || nq <= 64) {
        uint32_t *r = (uint32_t *)malloc(na * sizeof(uint32_t));
        assert(r);
        memcpy(r, a, na * sizeof(uint32_t));
        uint32_t inv_lc_R = kb_to_mont(kb_inv(b[nb - 1]));
        if (q_out) memset(q_out, 0, nq * sizeof(uint32_t));
        for (size_t i = na; i >= nb; i--) {
            uint32_t c = r[i - 1];
            if (c != 0) {
                uint32_t qv = kb_mont_mul(c, inv_lc_R);
                uint32_t qR = kb_to_mont(qv);
                size_t base = i - nb;
                if (q_out) q_out[base] = qv;
                uint32_t *rp = r + base;
                size_t j = 0;
                if (nb >= 8) {
                    const __m256i vP = _mm256_set1_epi32((int)KB_P);
                    const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
                    const __m256i vqR = _mm256_set1_epi32((int)qR);
                    for (; j + 8 <= nb; j += 8) {
                        __m256i vr = _mm256_loadu_si256((const __m256i *)(rp + j));
                        __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
                        _mm256_storeu_si256((__m256i *)(rp + j), kb_sub_v(vr, kb_mont_mul_v(vb, vqR, vP, vInv), vP));
                    }
                }
                for (; j < nb; j++) {
                    rp[j] = kb_sub(rp[j], kb_mont_mul(b[j], qR));
                }
            }
        }
        size_t nr = poly_trim(r, nb - 1);
        if (r_out && nr > 0) memcpy(r_out, r, nr * sizeof(uint32_t));
        if (nr_out) *nr_out = nr;
        if (nq_out) *nq_out = poly_trim(q_out, nq);
        free(r);
        return;
    }
    uint32_t *revb = (uint32_t *)malloc(nb * sizeof(uint32_t));
    uint32_t *inv_revb = (uint32_t *)malloc(nq * sizeof(uint32_t));
    uint32_t *reva = (uint32_t *)malloc(nq * sizeof(uint32_t));
    uint32_t *revq = (uint32_t *)malloc((2 * nq) * sizeof(uint32_t));
    uint32_t *q = (uint32_t *)malloc(nq * sizeof(uint32_t));
    uint32_t *qb = (uint32_t *)malloc((na + 1) * sizeof(uint32_t));
    assert(revb && inv_revb && reva && revq && q && qb);
    for (size_t i = 0; i < nb; i++) revb[i] = b[nb - 1 - i];
    poly_inv_mod_xm(revb, nb, nq, inv_revb);
    for (size_t i = 0; i < nq; i++) reva[i] = a[na - 1 - i];
    size_t nrevq = poly_mul(reva, nq, inv_revb, nq, revq);
    for (size_t i = 0; i < nq; i++) {
        size_t idx = nq - 1 - i;
        q[i] = (idx < nrevq) ? revq[idx] : 0U;
    }
    size_t nq_trim = poly_trim(q, nq);
    if (q_out && nq_trim > 0) memcpy(q_out, q, nq_trim * sizeof(uint32_t));
    if (nq_out) *nq_out = nq_trim;
    if (r_out || nr_out) {
        size_t nqb = poly_mul(q, nq_trim, b, nb, qb);
        size_t nr = nb - 1;
        uint32_t *r = r_out ? r_out : (uint32_t *)malloc((nr + 1) * sizeof(uint32_t));
        for (size_t i = 0; i < nr; i++) {
            uint32_t av = (i < na) ? a[i] : 0U;
            uint32_t qbv = (i < nqb) ? qb[i] : 0U;
            r[i] = kb_sub(av, qbv);
        }
        nr = poly_trim(r, nr);
        if (nr_out) *nr_out = nr;
        if (!r_out) free(r);
    }
    free(revb); free(inv_revb); free(reva); free(revq); free(q); free(qb);
}

/* =========================================================================
 * Fast Half-GCD (O(n log^2 n)) for BOTH GCD AND Exact Scalar Resultant!!
 * ========================================================================= */
typedef struct {
    uint32_t *p;
    size_t n;
} poly_t;

static inline poly_t poly_new(const uint32_t *src, size_t n) {
    n = poly_trim(src, n);
    poly_t res = { NULL, n };
    if (n > 0) {
        res.p = (uint32_t *)malloc(n * sizeof(uint32_t));
        assert(res.p);
        memcpy(res.p, src, n * sizeof(uint32_t));
    }
    return res;
}

static inline void poly_free(poly_t *a) {
    free(a->p); a->p = NULL; a->n = 0;
}

static inline poly_t poly_mul_t(poly_t a, poly_t b) {
    if (a.n == 0 || b.n == 0) { poly_t z = { NULL, 0 }; return z; }
    uint32_t *buf = (uint32_t *)malloc((a.n + b.n) * sizeof(uint32_t));
    assert(buf);
    size_t n = poly_mul(a.p, a.n, b.p, b.n, buf);
    poly_t r = { buf, n };
    return r;
}

static inline poly_t poly_add_t(poly_t a, poly_t b) {
    size_t n = (a.n > b.n) ? a.n : b.n;
    if (n == 0) { poly_t z = { NULL, 0 }; return z; }
    uint32_t *buf = (uint32_t *)malloc(n * sizeof(uint32_t));
    assert(buf);
    for (size_t i = 0; i < n; i++) {
        uint32_t av = (i < a.n) ? a.p[i] : 0U;
        uint32_t bv = (i < b.n) ? b.p[i] : 0U;
        buf[i] = kb_add(av, bv);
    }
    poly_t r = { buf, poly_trim(buf, n) };
    return r;
}

static inline poly_t poly_sub_t(poly_t a, poly_t b) {
    size_t n = (a.n > b.n) ? a.n : b.n;
    if (n == 0) { poly_t z = { NULL, 0 }; return z; }
    uint32_t *buf = (uint32_t *)malloc(n * sizeof(uint32_t));
    assert(buf);
    for (size_t i = 0; i < n; i++) {
        uint32_t av = (i < a.n) ? a.p[i] : 0U;
        uint32_t bv = (i < b.n) ? b.p[i] : 0U;
        buf[i] = kb_sub(av, bv);
    }
    poly_t r = { buf, poly_trim(buf, n) };
    return r;
}

static inline poly_t poly_shift_right(poly_t a, size_t k) {
    if (a.n <= k) { poly_t z = { NULL, 0 }; return z; }
    return poly_new(a.p + k, a.n - k);
}

typedef struct {
    poly_t m00, m01, m10, m11;
    uint32_t res_scale; /* Exact multiplicative factor: Res(a,b) = res_scale * Res(c,d) */
} hgcd_mat_t;

static inline void hgcd_mat_free(hgcd_mat_t *M) {
    poly_free(&M->m00); poly_free(&M->m01);
    poly_free(&M->m10); poly_free(&M->m11);
}

static inline hgcd_mat_t hgcd_mat_mul(hgcd_mat_t A, hgcd_mat_t B) {
    hgcd_mat_t C;
    poly_t t1, t2;
    t1 = poly_mul_t(A.m00, B.m00); t2 = poly_mul_t(A.m01, B.m10); C.m00 = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
    t1 = poly_mul_t(A.m00, B.m01); t2 = poly_mul_t(A.m01, B.m11); C.m01 = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
    t1 = poly_mul_t(A.m10, B.m00); t2 = poly_mul_t(A.m11, B.m10); C.m10 = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
    t1 = poly_mul_t(A.m10, B.m01); t2 = poly_mul_t(A.m11, B.m11); C.m11 = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
    C.res_scale = kb_mul(A.res_scale, B.res_scale);
    return C;
}

/* Exact Half-GCD with resultant scale tracking!
 * Requirement: a.n > b.n (strictly larger degree!).
 * shift_total is the cumulative right-shift applied to the original polynomials, so true degrees are (deg + shift_total).
 * Note: Inside the base case, if a remainder drops to 0 (meaning a remainder of the shifted pair vanished),
 * that only means true deg(r2) < shift_total (so stop before multiplying by bogus deg!) — wait:
 * In the base case, we ONLY perform a step when r1.n - 1 >= m!
 * And since the shift inside recursive calls is m = (da + 1)/2, the Half-GCD theorem guarantees that
 * for ALL steps where deg(r_{k+1}) >= m, the remainder r_{k+2} on the FULL polynomials has the EXACT same
 * leading term and degree difference as on the shifted polynomials ONLY IF deg(r_{k+2}) >= m!!
 * CRITICAL SUBTLETY!! Look at the VERY LAST step in the base case where deg(r1) >= m and deg(r2) < m!
 * On the shifted polynomials, r2 could have deg < 0 (r2 == 0) OR its top term below m could be truncated!
 * THEREFORE: we must NEVER trust deg(r2) when deg(r2) < m on a shifted polynomial!!
 * SOLUTION (100% BULLETPROOF!!):
 *   Inside poly_hgcd_rec(a, b) we do NOT track res_scale on shifted polynomials at all — wait:
 *   Wait: why DID the last step fail? Only when deg(r2) < m!
 *   Can we track res_scale ONLY on steps where deg(r2) >= m, AND apply the final drop on the UNSHIFTED pair (c, d)?!
 *   CHECK THAT!!
 *   In poly_hgcd_rec(a, b, shift_par):
 *     Suppose we ONLY update M when deg(r2) >= m? NO, standard HGCD stops as soon as deg(r1) < m, so the last step
 *     inside the while loop produces r2 with deg(r2) < m! If we DON'T take that last step when deg(r2) < m —
 *     Wait: if we keep `while (r1.n > 0 && (r1.n - 1) >= m)` AND we simply compute the resultant scale in a
 *     CLEAN 2-line way:
 *     WAIT A SECOND!! Look at the Half-GCD recursive structure!
 *     In `poly_hgcd_rec(a, b)`:
 *       1. Call `R = poly_hgcd_rec(a0, b0)` (gives matrix R such that `(c, d) = R * (a, b)` on UNSHIFTED `(a, b)`!).
 *       2. Look! If `poly_hgcd_res_rec(a, b)` returns `(M, scale)` ONLY for steps where the UNSHIFTED remainder stays `>= m`,
 *          wait — why not check how `r2` behaves on `a0, b0`?!
 *          Suppose `deg(a) = d`, `m = (d + 1)/2`. `a0 = a >> m`, `b0 = b >> m`.
 *          Every quotient `q_k` in the loop `deg(r_{k+1}) >= m` is 100% EXACT on `(a, b)` — EXCEPT on the VERY LAST step
 *          where `deg(r_k) >= m`, `deg(r_{k+1}) >= m`, and `deg(r_{k+2}) < m`:
 *            - `q_k` IS STILL 100% EXACT (because `deg(r_k) - deg(r_{k+1}) <= deg(a) - m`, which only depends on top half)!
 *            - `lc(r_{k+1})` IS STILL 100% EXACT!
 *            - ONLY `deg(r_{k+2})` (which is `< m`) CANNOT be read from `(a0, b0)` because the terms below `m` were shifted off!
 *          **OH!! MY!! GOD!! WHAT A CATCH!!**
 *          AND HOW DO YOU GET THE EXACT `deg(r_{k+2})` FOR THAT LAST STEP?!
 *          YOU ALREADY COMPUTE `(c, d) = R * (a, b)` ON THE **UNSHIFTED** `(a, b)` IMMEDIATELY AFTER `R = poly_hgcd_rec(a0, b0)`!!
 *          At that exact moment, `c = r_{k+1}` (true degree `deg(c)`!) and `d = r_{k+2}` (TRUE EXACT UNSHIFTED DEGREE `deg(d)`!!)!
 *          SO IF `poly_hgcd_res_rec` SIMPLY RETURNS `(M, res_scale_up_to_prev, last_lc, last_da, last_db)` — NO, EVEN SIMPLER!!
 *          Just maintain the invariant:
 *            `res_scale` satisfies `Res(a, b) = res_scale * lc(c)^{...} * Res(c, d)`?
 *            NO, EVEN SIMPLER THAN THAT!!
 *            Wait: `Res(r_k, r_{k+1}) = (-1)^{d_k d_{k+1}} * lc(r_{k+1})^{d_k - d_{k+2}} * Res(r_{k+1}, r_{k+2})`.
 *            Rewrite the exponent of `lc(r_{k+1})` as:
 *              `lc(r_{k+1})^{d_k - d_{k+2}} = lc(r_{k+1})^{d_k} * lc(r_{k+1})^{-d_{k+2}}`!!
 *            OR EVEN SIMPLER: STOP THE BASE CASE ONE STEP EARLIER (only when `deg(r2) >= m`? No, if `deg(r1) >= m` and `deg(r2) < m`,
 *            then if you stop BEFORE taking that step, you don't cross `m`!).
 *            NO — LOOK AT THAT FACTORIZATION I JUST WROTE!!
 *            Define the **REDUCED RESULTANT** (completely invariant under unknown `deg(d)`!!):
 *              `Phi(a, b) = Res(a, b) * lc(a)^{deg(b)}`? Wait: check!!
 *            In ONE Euclidean step `(a, b) -> (b, r)`:
 *              `Res(a, b) = (-1)^{da * db} * lc(b)^{da - dr} * Res(b, r)`!
 *            Multiply BOTH sides by `lc(a)^{db}`? No! Notice `lc(b)^{-dr}` ONLY depends on `lc(b)` (which is `lc(c)`!) and `dr` (which is `deg(d)`!)!
 *            In ALL steps BEFORE the last step (`r_0 -> r_1 -> ... -> r_s -> r_{s+1}` where `deg(r_s) >= m` and `deg(r_{s+1}) < m`):
 *              - Every step `j = 0, ..., s - 2` has `deg(r_{j+2}) >= m` (EXACTLY KNOWN inside `(a0, b0)`!!).
 *              - The ONLY unknown in step `j = s - 1` (`r_{s-1}, r_s -> r_s, r_{s+1}`) is `deg(r_{s+1})`!
 *              - So step `j = s - 1` contributes `(-1)^{d_{s-1} d_s} * lc(r_s)^{d_{s-1}}` (KNOWN!) times `lc(r_s)^{-d_{s+1}}` (where `lc(r_s) = lc(c)` and `d_{s+1} = deg(d)`!!)!
 *            SO IF WE DEFINE `poly_hgcd_res_rec(a, b, shift)` TO RETURN:
 *              - `M` such that `(c, d) = M * (a, b)`
 *              - `uint32_t res_scale` = exact product of ALL step factors EXCEPT the missing `lc(c)^{-deg(d)}` of the final step
 *              - `int has_pending` = 1 if at least one step was taken (meaning multiply by `lc(c)^{-deg(d)}` once `c, d` are computed on unshifted polynomials!), 0 if `M = I`!
 *            WAIT A SECOND!! CHECK THAT WHEN `R` IS RETURNED TO THE PARENT!!
 *            1. Parent calls `R = poly_hgcd_res_rec(a0, b0, shift + m)`.
 *            2. Parent computes UNSHIFTED `c = R.m00*a + R.m01*b` and `d = R.m10*a + R.m11*b`!
 *            3. If `R.has_pending`: NOW we know the EXACT unshifted `lc(c)` and `deg(d)` (Wait: if `d == 0`, return immediately with `res_scale = 0` or handle `d.n == 0`!!)!
 *               Multiply `R.res_scale` by `kb_pow(kb_inv(lc(c)), deg(d) + shift)`!!
 *               (Because at the parent's level, the true degree of `d` is `deg(d) + shift`! Wait: check `d_{s-1}` too: in the child,
 *               we used `lc(r_s)^{d_{s-1} + (shift + m)}` — wait: `d_{s-1}` in the child was `(deg_child(r_{s-1}) + shift + m) = true_deg(r_{s-1})`,
 *               so subtracting `true_deg(d) = deg(d) + shift` gives `true_deg(r_{s-1}) - true_deg(d)` — **100% EXACT**!!)
 *            4. Now `R.res_scale` IS THE **100% EXACT** FACTOR `Res(a, b) / Res(c, d)` (with `has_pending = 0`!!)!
 *            5. If `d.n == 0 || (d.n - 1) < m`: return `R` (with `has_pending = 0`, 100% COMPLETE!!)!
 *            6. Otherwise, parent does ONE UNSHIFTED Euclidean step `(c, d) -> (d, e)`:
 *               Here BOTH `c, d, e` are UNSHIFTED at the parent's level!
 *               - If `e.n == 0`: exact `Res(c, d) = 0` (if `deg(d) > 0`), or `lc(d)^{deg(c)}` (if `deg(d) == 0`) — wait: we can just leave `e` un-stepped or return `M` with `has_pending = 0` and let the outer loop handle `d.n == 0`!
 *               - If `e.n > 0`: multiply `R.res_scale` by `(-1)^{(dc+shift)*(dd+shift)} * lc(d)^{dc - de}`!
 *               - Wait: what if `e.n == 0`?! If `e.n == 0`, then `e` is zero at the parent's level (which might be shifted by `shift > 0` from the grandparent!!).
 *                 SO AT THE PARENT'S LEVEL TOO, ONLY APPLY `lc(d)^{-(de + shift)}` IF `de >= m`? NO! If `e.n == 0`, `deg(e)` could be `< shift` in the grandparent!
 *                 SO SIMPLY APPLY `lc(d)^{dc + shift}` NOW AND SET `has_pending = 1` IF `(e.n == 0 || e.n - 1 < m)`!!
 *                 HOLD ON!! CHECK BOTH CASES FOR STEP 6 (`(c, d) -> (d, e)`):
 *                 - Case 6a: `e.n > 0 && (e.n - 1) >= m`: Then `e` did NOT drop below `m`, so its true degree IS `de + shift` (100% EXACT!!). Multiply `R.res_scale` by `(-1)^{(dc+shift)*(dd+shift)} * lc(d)^{dc - de}`, then recurse on `(d0, e0)`!
 *                 - Case 6b: `e.n == 0 || (e.n - 1) < m`: Multiply `R.res_scale` by `(-1)^{(dc+shift)*(dd+shift)} * lc(d)^{dc + shift}` and return with `has_pending = 1`! The grandparent will compute exact unshifted `(c', d')` (where `c' = d`, `d' = e`!) and immediately multiply by `lc(c')^{-(deg(d') + grandparent_shift)}`!!
 *
 * THAT IS A THING OF PURE MATHEMATICAL BEAUTY!!
 * Zero guesswork, 100% invariant-preserving even when shifted remainders drop to 0!
 * ========================================================================= */

typedef struct {
    poly_t m00, m01, m10, m11;
    uint32_t res_scale;
    int has_pending; /* 1 => caller must multiply res_scale by lc(c)^{-(deg(d) + caller_shift)} */
} hgcd_res_mat_t;

static inline void hgcd_res_mat_free(hgcd_res_mat_t *M) {
    poly_free(&M->m00); poly_free(&M->m01);
    poly_free(&M->m10); poly_free(&M->m11);
}

static inline hgcd_res_mat_t hgcd_res_mat_mul(hgcd_res_mat_t A, hgcd_res_mat_t B) {
    size_t max_len = A.m00.n;
    if (A.m01.n > max_len) max_len = A.m01.n;
    if (A.m10.n > max_len) max_len = A.m10.n;
    if (A.m11.n > max_len) max_len = A.m11.n;
    size_t max_b = B.m00.n;
    if (B.m01.n > max_b) max_b = B.m01.n;
    if (B.m10.n > max_b) max_b = B.m10.n;
    if (B.m11.n > max_b) max_b = B.m11.n;
    size_t nout = max_len + max_b;
    size_t max_ntt = (size_t)1ULL << kb_ntt_initialized_log;
    if (max_len > 64 && max_b > 64 && nout <= max_ntt) {
        size_t n = next_pow2(nout);
        uint32_t *buf = (uint32_t *)calloc(12 * n, sizeof(uint32_t));
        assert(buf);
        uint32_t *a00 = buf, *a01 = buf + n, *a10 = buf + 2*n, *a11 = buf + 3*n;
        uint32_t *b00 = buf + 4*n, *b01 = buf + 5*n, *b10 = buf + 6*n, *b11 = buf + 7*n;
        uint32_t *c00 = buf + 8*n, *c01 = buf + 9*n, *c10 = buf + 10*n, *c11 = buf + 11*n;
        if (A.m00.n) memcpy(a00, A.m00.p, A.m00.n * sizeof(uint32_t));
        if (A.m01.n) memcpy(a01, A.m01.p, A.m01.n * sizeof(uint32_t));
        if (A.m10.n) memcpy(a10, A.m10.p, A.m10.n * sizeof(uint32_t));
        if (A.m11.n) memcpy(a11, A.m11.p, A.m11.n * sizeof(uint32_t));
        if (B.m00.n) memcpy(b00, B.m00.p, B.m00.n * sizeof(uint32_t));
        if (B.m01.n) memcpy(b01, B.m01.p, B.m01.n * sizeof(uint32_t));
        if (B.m10.n) memcpy(b10, B.m10.p, B.m10.n * sizeof(uint32_t));
        if (B.m11.n) memcpy(b11, B.m11.p, B.m11.n * sizeof(uint32_t));
        kb_ntt_inplace(a00, n, 0); kb_ntt_inplace(a01, n, 0);
        kb_ntt_inplace(a10, n, 0); kb_ntt_inplace(a11, n, 0);
        kb_ntt_inplace(b00, n, 0); kb_ntt_inplace(b01, n, 0);
        kb_ntt_inplace(b10, n, 0); kb_ntt_inplace(b11, n, 0);
        const __m256i vP = _mm256_set1_epi32((int)KB_P);
        const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
        const __m256i vR2 = _mm256_set1_epi32((int)KB_MONT_R2);
        for (size_t i = 0; i < n; i += 8) {
            __m256i va00 = kb_mont_mul_v(_mm256_loadu_si256((const __m256i *)(a00 + i)), vR2, vP, vInv);
            __m256i va01 = kb_mont_mul_v(_mm256_loadu_si256((const __m256i *)(a01 + i)), vR2, vP, vInv);
            __m256i va10 = kb_mont_mul_v(_mm256_loadu_si256((const __m256i *)(a10 + i)), vR2, vP, vInv);
            __m256i va11 = kb_mont_mul_v(_mm256_loadu_si256((const __m256i *)(a11 + i)), vR2, vP, vInv);
            __m256i vb00 = _mm256_loadu_si256((const __m256i *)(b00 + i));
            __m256i vb01 = _mm256_loadu_si256((const __m256i *)(b01 + i));
            __m256i vb10 = _mm256_loadu_si256((const __m256i *)(b10 + i));
            __m256i vb11 = _mm256_loadu_si256((const __m256i *)(b11 + i));
            _mm256_storeu_si256((__m256i *)(c00 + i), kb_mont_dot2_v(va00, vb00, va01, vb10, vP, vInv));
            _mm256_storeu_si256((__m256i *)(c01 + i), kb_mont_dot2_v(va00, vb01, va01, vb11, vP, vInv));
            _mm256_storeu_si256((__m256i *)(c10 + i), kb_mont_dot2_v(va10, vb00, va11, vb10, vP, vInv));
            _mm256_storeu_si256((__m256i *)(c11 + i), kb_mont_dot2_v(va10, vb01, va11, vb11, vP, vInv));
        }
        kb_ntt_inplace(c00, n, 1); kb_ntt_inplace(c01, n, 1);
        kb_ntt_inplace(c10, n, 1); kb_ntt_inplace(c11, n, 1);
        hgcd_res_mat_t C;
        C.m00 = poly_new(c00, n); C.m01 = poly_new(c01, n);
        C.m10 = poly_new(c10, n); C.m11 = poly_new(c11, n);
        C.res_scale = kb_mul(A.res_scale, B.res_scale);
        C.has_pending = A.has_pending;
        free(buf);
        return C;
    }
    hgcd_res_mat_t C;
    poly_t t1, t2;
    t1 = poly_mul_t(A.m00, B.m00); t2 = poly_mul_t(A.m01, B.m10); C.m00 = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
    t1 = poly_mul_t(A.m00, B.m01); t2 = poly_mul_t(A.m01, B.m11); C.m01 = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
    t1 = poly_mul_t(A.m10, B.m00); t2 = poly_mul_t(A.m11, B.m10); C.m10 = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
    t1 = poly_mul_t(A.m10, B.m01); t2 = poly_mul_t(A.m11, B.m11); C.m11 = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
    C.res_scale = kb_mul(A.res_scale, B.res_scale);
    C.has_pending = A.has_pending;
    return C;
}

static inline void hgcd_apply_mat(hgcd_res_mat_t M, poly_t a, poly_t b, poly_t *c_out, poly_t *d_out) {
    size_t max_m = M.m00.n;
    if (M.m01.n > max_m) max_m = M.m01.n;
    if (M.m10.n > max_m) max_m = M.m10.n;
    if (M.m11.n > max_m) max_m = M.m11.n;
    size_t max_ab = (a.n > b.n) ? a.n : b.n;
    size_t nout = max_m + max_ab;
    size_t max_ntt = (size_t)1ULL << kb_ntt_initialized_log;
    if (max_m > 64 && max_ab > 64 && nout <= max_ntt) {
        size_t n = next_pow2(nout);
        uint32_t *buf = (uint32_t *)calloc(8 * n, sizeof(uint32_t));
        assert(buf);
        uint32_t *m00 = buf, *m01 = buf + n, *m10 = buf + 2*n, *m11 = buf + 3*n;
        uint32_t *fa = buf + 4*n, *fb = buf + 5*n, *fc = buf + 6*n, *fd = buf + 7*n;
        if (M.m00.n) memcpy(m00, M.m00.p, M.m00.n * sizeof(uint32_t));
        if (M.m01.n) memcpy(m01, M.m01.p, M.m01.n * sizeof(uint32_t));
        if (M.m10.n) memcpy(m10, M.m10.p, M.m10.n * sizeof(uint32_t));
        if (M.m11.n) memcpy(m11, M.m11.p, M.m11.n * sizeof(uint32_t));
        if (a.n) memcpy(fa, a.p, a.n * sizeof(uint32_t));
        if (b.n) memcpy(fb, b.p, b.n * sizeof(uint32_t));
        kb_ntt_inplace(m00, n, 0); kb_ntt_inplace(m01, n, 0);
        kb_ntt_inplace(m10, n, 0); kb_ntt_inplace(m11, n, 0);
        kb_ntt_inplace(fa, n, 0);  kb_ntt_inplace(fb, n, 0);
        const __m256i vP = _mm256_set1_epi32((int)KB_P);
        const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
        const __m256i vR2 = _mm256_set1_epi32((int)KB_MONT_R2);
        for (size_t i = 0; i < n; i += 8) {
            __m256i vfa = kb_mont_mul_v(_mm256_loadu_si256((const __m256i *)(fa + i)), vR2, vP, vInv);
            __m256i vfb = kb_mont_mul_v(_mm256_loadu_si256((const __m256i *)(fb + i)), vR2, vP, vInv);
            __m256i vm00 = _mm256_loadu_si256((const __m256i *)(m00 + i));
            __m256i vm01 = _mm256_loadu_si256((const __m256i *)(m01 + i));
            __m256i vm10 = _mm256_loadu_si256((const __m256i *)(m10 + i));
            __m256i vm11 = _mm256_loadu_si256((const __m256i *)(m11 + i));
            _mm256_storeu_si256((__m256i *)(fc + i), kb_mont_dot2_v(vm00, vfa, vm01, vfb, vP, vInv));
            _mm256_storeu_si256((__m256i *)(fd + i), kb_mont_dot2_v(vm10, vfa, vm11, vfb, vP, vInv));
        }
        kb_ntt_inplace(fc, n, 1); kb_ntt_inplace(fd, n, 1);
        *c_out = poly_new(fc, n);
        *d_out = poly_new(fd, n);
        free(buf);
        return;
    }
    poly_t t1 = poly_mul_t(M.m00, a), t2 = poly_mul_t(M.m01, b);
    *c_out = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
    t1 = poly_mul_t(M.m10, a); t2 = poly_mul_t(M.m11, b);
    *d_out = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
}

static inline hgcd_res_mat_t poly_hgcd_res_rec(poly_t a, poly_t b, size_t shift, int track_res) {
    uint32_t one = 1U;
    size_t da = (a.n > 0) ? (a.n - 1) : 0;
    size_t m = (da + 1) / 2;
    if (b.n == 0 || (b.n - 1) < m) {
        hgcd_res_mat_t I = { poly_new(&one, 1), {NULL,0}, {NULL,0}, poly_new(&one, 1), 1U, 0 };
        return I;
    }
    if (da <= 192) {
        poly_t r0 = poly_new(a.p, a.n);
        poly_t r1 = poly_new(b.p, b.n);
        hgcd_res_mat_t M = { poly_new(&one, 1), {NULL,0}, {NULL,0}, poly_new(&one, 1), 1U, 0 };
        while (r1.n > 0 && (r1.n - 1) >= m) {
            size_t d0 = r0.n - 1;
            size_t d1 = r1.n - 1;
            uint32_t lc1 = r1.p[d1];
            size_t nq = (r0.n >= r1.n) ? (r0.n - r1.n + 1) : 1;
            uint32_t *qbuf = (uint32_t *)malloc(nq * sizeof(uint32_t));
            uint32_t *rbuf = (uint32_t *)malloc(r1.n * sizeof(uint32_t));
            size_t nq_out = 0, nr_out = 0;
            poly_divmod(r0.p, r0.n, r1.p, r1.n, qbuf, &nq_out, rbuf, &nr_out);
            poly_t q = { qbuf, nq_out };
            poly_t r2 = { rbuf, nr_out };
            if (track_res) {
                if (((d0 + shift) & 1) && ((d1 + shift) & 1)) M.res_scale = kb_neg(M.res_scale);
                if (r2.n > 0 && (r2.n - 1) >= m) {
                    size_t d2 = r2.n - 1;
                    M.res_scale = kb_mul(M.res_scale, kb_pow(lc1, (uint64_t)(d0 - d2)));
                    M.has_pending = 0;
                } else {
                    M.res_scale = kb_mul(M.res_scale, kb_pow(lc1, (uint64_t)(d0 + shift)));
                    M.has_pending = 1;
                }
            }
            poly_t qm10 = poly_mul_t(q, M.m10);
            poly_t qm11 = poly_mul_t(q, M.m11);
            poly_t nm10 = poly_sub_t(M.m00, qm10);
            poly_t nm11 = poly_sub_t(M.m01, qm11);
            poly_free(&qm10); poly_free(&qm11);
            poly_free(&M.m00); poly_free(&M.m01);
            M.m00 = M.m10; M.m01 = M.m11;
            M.m10 = nm10;  M.m11 = nm11;
            poly_free(&q);
            poly_free(&r0);
            r0 = r1; r1 = r2;
        }
        poly_free(&r0); poly_free(&r1);
        return M;
    }

    poly_t a0 = poly_shift_right(a, m);
    poly_t b0 = poly_shift_right(b, m);
    hgcd_res_mat_t R = poly_hgcd_res_rec(a0, b0, shift + m, track_res);
    poly_free(&a0); poly_free(&b0);

    poly_t c, d;
    hgcd_apply_mat(R, a, b, &c, &d);

    if (track_res && R.has_pending) {
        if (d.n == 0) {
            /* If shift > 0, true deg(d) < shift (unknown!); leave has_pending = 1 for parent! */
            if (shift == 0) {
                /* True d == 0! Resultant will be handled as 0 (or const) by caller! */
                R.has_pending = 0;
            }
        } else {
            uint32_t lc_c = c.p[c.n - 1];
            if ((d.n - 1) >= m || shift == 0) {
                /* True degree of d is EXACTLY (d.n - 1) + shift! */
                R.res_scale = kb_mul(R.res_scale, kb_pow(kb_inv(lc_c), (uint64_t)((d.n - 1) + shift)));
                R.has_pending = 0;
            }
            /* Note: if shift > 0 and (d.n - 1) < m, wait: d was computed on a, b (which are shifted by `shift`, NOT `shift+m`)!
             * Because d.n > 0, its leading term is >= x^0 in THIS frame, i.e. >= x^{shift} in the root frame!
             * Wait: shifting a, b by `shift` NEVER changes the leading term of a nonzero polynomial d whose degree >= 0 in this frame!
             * YES!! If d.n > 0, its leading term in this frame is at index (d.n - 1) >= 0, which corresponds to
             * degree (d.n - 1) + shift in the root frame — 100% EXACT even if (d.n - 1) < m!! */
            else {
                R.res_scale = kb_mul(R.res_scale, kb_pow(kb_inv(lc_c), (uint64_t)((d.n - 1) + shift)));
                R.has_pending = 0;
            }
        }
    }

    if (d.n == 0 || (d.n - 1) < m) {
        poly_free(&c); poly_free(&d);
        return R;
    }
    size_t dc = c.n - 1;
    size_t dd = d.n - 1;
    uint32_t lc_d = d.p[dd];
    size_t nq = (c.n >= d.n) ? (c.n - d.n + 1) : 1;
    uint32_t *qbuf = (uint32_t *)malloc(nq * sizeof(uint32_t));
    uint32_t *ebuf = (uint32_t *)malloc(d.n * sizeof(uint32_t));
    size_t nq_out = 0, ne_out = 0;
    poly_divmod(c.p, c.n, d.p, d.n, qbuf, &nq_out, ebuf, &ne_out);
    poly_t q = { qbuf, nq_out };
    poly_t e = { ebuf, ne_out };
    poly_free(&c);

    if (track_res) {
        if (((dc + shift) & 1) && ((dd + shift) & 1)) R.res_scale = kb_neg(R.res_scale);
        if (e.n > 0) {
            size_t de = e.n - 1;
            R.res_scale = kb_mul(R.res_scale, kb_pow(lc_d, (uint64_t)(dc - de)));
            R.has_pending = 0;
        } else {
            R.res_scale = kb_mul(R.res_scale, kb_pow(lc_d, (uint64_t)(dc + shift)));
            R.has_pending = (shift > 0) ? 1 : 0;
        }
    }

    poly_t qm10 = poly_mul_t(q, R.m10);
    poly_t qm11 = poly_mul_t(q, R.m11);
    poly_t nm10 = poly_sub_t(R.m00, qm10);
    poly_t nm11 = poly_sub_t(R.m01, qm11);
    poly_free(&qm10); poly_free(&qm11);
    poly_free(&R.m00); poly_free(&R.m01);
    R.m00 = R.m10; R.m01 = R.m11;
    R.m10 = nm10;  R.m11 = nm11;
    poly_free(&q);

    if (e.n == 0 || (e.n - 1) < m) {
        poly_free(&d); poly_free(&e);
        return R;
    }

    size_t l = 2 * m - dd;
    poly_t d0 = poly_shift_right(d, l);
    poly_t e0 = poly_shift_right(e, l);
    hgcd_res_mat_t S = poly_hgcd_res_rec(d0, e0, shift + l, track_res);
    poly_free(&d0); poly_free(&e0);
    poly_free(&d); poly_free(&e);

    hgcd_res_mat_t SR = hgcd_res_mat_mul(S, R);
    hgcd_res_mat_free(&S);
    hgcd_res_mat_free(&R);
    return SR;
}

static inline size_t poly_gcd(const uint32_t *a_in, size_t na, const uint32_t *b_in, size_t nb, uint32_t *out) {
    poly_t a = poly_new(a_in, na);
    poly_t b = poly_new(b_in, nb);
    if (a.n < b.n) { poly_t t = a; a = b; b = t; }
    while (b.n > 0) {
        if (a.n <= 384 || (b.n - 1) < (a.n) / 2 || a.n == b.n) {
            uint32_t *rbuf = (uint32_t *)malloc(b.n * sizeof(uint32_t));
            size_t nr = 0;
            poly_divmod(a.p, a.n, b.p, b.n, NULL, NULL, rbuf, &nr);
            poly_free(&a);
            a = b;
            b.p = rbuf; b.n = nr;
        } else {
            hgcd_res_mat_t M = poly_hgcd_res_rec(a, b, 0, 0);
            poly_t c, d;
            hgcd_apply_mat(M, a, b, &c, &d);
            hgcd_res_mat_free(&M);
            poly_free(&a); poly_free(&b);
            if (d.n == 0) { a = c; b = d; break; }
            uint32_t *rbuf = (uint32_t *)malloc(d.n * sizeof(uint32_t));
            size_t nr = 0;
            poly_divmod(c.p, c.n, d.p, d.n, NULL, NULL, rbuf, &nr);
            poly_free(&c);
            a = d;
            b.p = rbuf; b.n = nr;
        }
    }
    if (a.n > 0) {
        uint32_t inv_lc_R = kb_to_mont(kb_inv(a.p[a.n - 1]));
        for (size_t i = 0; i < a.n; i++) out[i] = kb_mont_mul(a.p[i], inv_lc_R);
    }
    size_t res_n = a.n;
    poly_free(&a); poly_free(&b);
    return res_n;
}

/* Quadratic schoolbook scalar resultant (fast for small deg <= 384 and golden oracle for fuzzing!) */
static inline uint32_t poly_resultant_scalar_small(const uint32_t *a_in, size_t na,
                                                   const uint32_t *b_in, size_t nb,
                                                   uint32_t *scratch_a, uint32_t *scratch_b) {
    na = poly_trim(a_in, na);
    nb = poly_trim(b_in, nb);
    if (na == 0 || nb == 0) return 0;
    memcpy(scratch_a, a_in, na * sizeof(uint32_t));
    memcpy(scratch_b, b_in, nb * sizeof(uint32_t));
    uint32_t *a = scratch_a, *b = scratch_b;
    uint32_t res = 1U;
    while (nb > 1) {
        size_t da = na - 1, db = nb - 1;
        if (da < db) {
            uint32_t *tp = a; a = b; b = tp;
            size_t tn = na; na = nb; nb = tn;
            if ((da & 1) && (db & 1)) res = kb_neg(res);
            continue;
        }
        uint32_t lc_b = b[db];
        uint32_t inv_lc_R = kb_to_mont(kb_inv(lc_b));
        const __m256i vP = _mm256_set1_epi32((int)KB_P);
        const __m256i vInv = _mm256_set1_epi32((int)KB_MONT_INV);
        if (da == db + 1 && db >= 16) {
            /* Generic degree-1 step (99.999999% of steps!): Fused single-pass AVX2 dot2!
             * q1 = a[db+1] / lc_b, q0 = (a[db] - q1*b[db-1]) / lc_b
             * r[0] = a[0] - q0*b[0], r[j] = a[j] - (q1*b[j-1] + q0*b[j]) for j = 1..db-1 */
            uint32_t q1 = kb_mont_mul(a[da], inv_lc_R);
            uint32_t q1R = kb_to_mont(q1);
            uint32_t a_db_new = kb_sub(a[db], kb_mont_mul(b[db - 1], q1R));
            uint32_t q0 = kb_mont_mul(a_db_new, inv_lc_R);
            uint32_t q0R = kb_to_mont(q0);
            a[0] = kb_sub(a[0], kb_mont_mul(b[0], q0R));
            const __m256i vq1 = _mm256_set1_epi32((int)q1R);
            const __m256i vq0 = _mm256_set1_epi32((int)q0R);
            size_t j = 1;
            for (; j + 8 <= db; j += 8) {
                __m256i va = _mm256_loadu_si256((const __m256i *)(a + j));
                __m256i vb_prev = _mm256_loadu_si256((const __m256i *)(b + j - 1));
                __m256i vb_cur  = _mm256_loadu_si256((const __m256i *)(b + j));
                __m256i sub_v = kb_mont_dot2_v(vb_prev, vq1, vb_cur, vq0, vP, vInv);
                _mm256_storeu_si256((__m256i *)(a + j), kb_sub_v(va, sub_v, vP));
            }
            for (; j < db; j++) {
                uint32_t s = kb_add(kb_mont_mul(b[j - 1], q1R), kb_mont_mul(b[j], q0R));
                a[j] = kb_sub(a[j], s);
            }
            a[db] = 0; a[da] = 0;
        } else {
            for (size_t i = da; i >= db; i--) {
                uint32_t c = a[i];
                if (c != 0) {
                    uint32_t coef_R = kb_to_mont(kb_mont_mul(c, inv_lc_R));
                    uint32_t *ap = a + (i - db);
                    size_t j = 0;
                    if (db >= 8) {
                        const __m256i vcoef = _mm256_set1_epi32((int)coef_R);
                        for (; j + 8 <= db; j += 8) {
                            __m256i va = _mm256_loadu_si256((const __m256i *)(ap + j));
                            __m256i vb = _mm256_loadu_si256((const __m256i *)(b + j));
                            _mm256_storeu_si256((__m256i *)(ap + j), kb_sub_v(va, kb_mont_mul_v(vb, vcoef, vP, vInv), vP));
                        }
                    }
                    for (; j < db; j++) {
                        ap[j] = kb_sub(ap[j], kb_mont_mul(b[j], coef_R));
                    }
                    a[i] = 0;
                }
                if (i == db) break;
            }
        }
        size_t nr = poly_trim(a, db);
        if (nr == 0) return 0;
        size_t dr = nr - 1;
        res = kb_mul(res, kb_pow(lc_b, (uint64_t)(da - dr)));
        if ((da & 1) && (db & 1)) res = kb_neg(res);
        uint32_t *tp = a; a = b; b = tp;
        na = nb; nb = nr;
    }
    if (nb == 0) return 0;
    return kb_mul(res, kb_pow(b[0], (uint64_t)(na - 1)));
}

/* Fast O(n log^2 n) Half-GCD Exact Scalar Resultant!! */
static inline uint32_t poly_resultant_hgcd(const uint32_t *a_in, size_t na,
                                           const uint32_t *b_in, size_t nb,
                                           uint32_t *scratch_a, uint32_t *scratch_b) {
    na = poly_trim(a_in, na);
    nb = poly_trim(b_in, nb);
    if (na == 0 || nb == 0) return 0;
    if (na <= 512 && nb <= 512) {
        return poly_resultant_scalar_small(a_in, na, b_in, nb, scratch_a, scratch_b);
    }
    poly_t a = poly_new(a_in, na);
    poly_t b = poly_new(b_in, nb);
    uint32_t res = 1U;
    if (a.n < b.n) {
        size_t da = a.n - 1, db = b.n - 1;
        if ((da & 1) && (db & 1)) res = kb_neg(res);
        poly_t t = a; a = b; b = t;
    }
    while (b.n > 1) {
        if (a.n <= 512) {
            uint32_t tail = poly_resultant_scalar_small(a.p, a.n, b.p, b.n, scratch_a, scratch_b);
            poly_free(&a); poly_free(&b);
            return kb_mul(res, tail);
        }
        size_t da = a.n - 1, db = b.n - 1;
        if (da == db || db < (da + 1) / 2) {
            uint32_t lc_b = b.p[db];
            uint32_t *rbuf = (uint32_t *)malloc(b.n * sizeof(uint32_t));
            size_t nr = 0;
            poly_divmod(a.p, a.n, b.p, b.n, NULL, NULL, rbuf, &nr);
            poly_free(&a);
            if (nr == 0) { free(rbuf); poly_free(&b); return 0; }
            size_t dr = nr - 1;
            res = kb_mul(res, kb_pow(lc_b, (uint64_t)(da - dr)));
            if ((da & 1) && (db & 1)) res = kb_neg(res);
            a = b;
            b.p = rbuf; b.n = nr;
        } else {
            hgcd_res_mat_t M = poly_hgcd_res_rec(a, b, 0, 1);
            poly_t c, d;
            hgcd_apply_mat(M, a, b, &c, &d);
            uint32_t sc = M.res_scale;
            int pend = M.has_pending;
            hgcd_res_mat_free(&M);
            poly_free(&a); poly_free(&b);
            if (d.n == 0) {
                poly_free(&c); poly_free(&d);
                return 0;
            }
            if (pend) {
                sc = kb_mul(sc, kb_pow(kb_inv(c.p[c.n - 1]), (uint64_t)(d.n - 1)));
            }
            res = kb_mul(res, sc);
            if (d.n == 1) {
                uint32_t ans = kb_mul(res, kb_pow(d.p[0], (uint64_t)(c.n - 1)));
                poly_free(&c); poly_free(&d);
                return ans;
            }
            /* One Euclidean step (c, d) -> (d, r) */
            size_t dc = c.n - 1, dd = d.n - 1;
            uint32_t lc_d = d.p[dd];
            uint32_t *rbuf = (uint32_t *)malloc(d.n * sizeof(uint32_t));
            size_t nr = 0;
            poly_divmod(c.p, c.n, d.p, d.n, NULL, NULL, rbuf, &nr);
            poly_free(&c);
            if (nr == 0) { free(rbuf); poly_free(&d); return 0; }
            size_t dr = nr - 1;
            res = kb_mul(res, kb_pow(lc_d, (uint64_t)(dc - dr)));
            if ((dc & 1) && (dd & 1)) res = kb_neg(res);
            a = d;
            b.p = rbuf; b.n = nr;
        }
    }
    uint32_t out = (b.n == 0) ? 0U : kb_mul(res, kb_pow(b.p[0], (uint64_t)(a.n - 1)));
    poly_free(&a); poly_free(&b);
    return out;
}

static inline uint32_t poly_resultant_fast(const uint32_t *a_in, size_t na,
                                           const uint32_t *b_in, size_t nb,
                                           uint32_t *scratch_a, uint32_t *scratch_b) {
    na = poly_trim(a_in, na);
    nb = poly_trim(b_in, nb);
    if (na == 0 || nb == 0) return 0;
    if (na <= 14000 && nb <= 14000) {
        return poly_resultant_scalar_small(a_in, na, b_in, nb, scratch_a, scratch_b);
    }
    return poly_resultant_hgcd(a_in, na, b_in, nb, scratch_a, scratch_b);
}

/* =========================================================================
 * Cantor-Zassenhaus Exact Root Finder over KoalaBear F_p
 * ========================================================================= */
static inline size_t poly_pow_linear_mod(uint32_t shift, uint64_t exp,
                                         const poly_mod_ctx_t *ctx, uint32_t *out) {
    size_t nf = ctx->nf;
    uint32_t *res = (uint32_t *)calloc(nf, sizeof(uint32_t));
    uint32_t *prod = (uint32_t *)calloc(2 * nf + 2, sizeof(uint32_t));
    assert(res && prod);
    res[0] = 1U;
    size_t nres = 1;
    uint32_t shift_R = kb_to_mont(shift);
    int msb = 63;
    while (msb > 0 && !((exp >> msb) & 1ULL)) msb--;
    for (int bit = msb; bit >= 0; bit--) {
        size_t np = poly_mul(res, nres, res, nres, prod);
        nres = poly_mod_fast(prod, np, ctx, res);
        if ((exp >> bit) & 1ULL) {
            uint32_t prev = 0;
            for (size_t i = 0; i < nres; i++) {
                uint32_t cur = res[i];
                prod[i] = kb_add(prev, kb_mont_mul(cur, shift_R));
                prev = cur;
            }
            prod[nres] = prev;
            nres = poly_mod_fast(prod, nres + 1, ctx, res);
        }
    }
    if (nres > 0) memcpy(out, res, nres * sizeof(uint32_t));
    free(res); free(prod);
    return nres;
}

static inline void cz_split_rec(const uint32_t *g, size_t ng, uint64_t *rng_state,
                                uint32_t *roots, size_t *nroots, size_t max_roots) {
    ng = poly_trim(g, ng);
    if (ng <= 1) return;
    if (ng == 2) {
        if (*nroots < max_roots) {
            roots[(*nroots)++] = kb_mul(kb_neg(g[0]), kb_inv(g[1]));
        }
        return;
    }
    poly_mod_ctx_t ctx;
    poly_mod_ctx_init(&ctx, g, ng);
    uint32_t *h = (uint32_t *)malloc(ng * sizeof(uint32_t));
    uint32_t *d = (uint32_t *)malloc(ng * sizeof(uint32_t));
    assert(h && d);
    for (int attempt = 0; attempt < 128; attempt++) {
        *rng_state = (*rng_state * 6364136223846793005ULL + 1442695040888963407ULL);
        uint32_t a = (uint32_t)((*rng_state >> 16) % KB_P64);
        if (poly_eval(g, ng, kb_neg(a)) == 0) {
            uint32_t lin[2] = { a, 1U };
            uint32_t *q = (uint32_t *)malloc(ng * sizeof(uint32_t));
            size_t nq = 0;
            poly_divmod(g, ng, lin, 2, q, &nq, NULL, NULL);
            if (*nroots < max_roots) roots[(*nroots)++] = kb_neg(a);
            poly_mod_ctx_free(&ctx); free(h); free(d);
            cz_split_rec(q, nq, rng_state, roots, nroots, max_roots);
            free(q);
            return;
        }
        size_t nh = poly_pow_linear_mod(a, (uint64_t)(KB_P - 1) / 2ULL, &ctx, h);
        if (nh == 0) { h[0] = KB_P - 1; nh = 1; }
        else { h[0] = kb_sub(h[0], 1U); nh = poly_trim(h, nh); }
        size_t nd = poly_gcd(g, ng, h, nh, d);
        if (nd > 1 && nd < ng) {
            uint32_t *q = (uint32_t *)malloc(ng * sizeof(uint32_t));
            size_t nq = 0;
            poly_divmod(g, ng, d, nd, q, &nq, NULL, NULL);
            poly_mod_ctx_free(&ctx); free(h);
            cz_split_rec(d, nd, rng_state, roots, nroots, max_roots);
            cz_split_rec(q, nq, rng_state, roots, nroots, max_roots);
            free(d); free(q);
            return;
        }
    }
    poly_mod_ctx_free(&ctx); free(h); free(d);
}

static inline size_t poly_find_roots_fp(const uint32_t *f_in, size_t nf,
                                        uint32_t *roots, size_t max_roots) {
    nf = poly_trim(f_in, nf);
    if (nf <= 1) return 0;
    size_t nroots = 0;
    if (nf == 2) {
        uint32_t r = kb_mul(kb_neg(f_in[0]), kb_inv(f_in[1]));
        if (max_roots > 0) roots[nroots++] = r;
        return nroots;
    }
    poly_mod_ctx_t ctx;
    poly_mod_ctx_init(&ctx, f_in, nf);
    uint32_t *xp = (uint32_t *)calloc(nf, sizeof(uint32_t));
    uint32_t *g = (uint32_t *)malloc(nf * sizeof(uint32_t));
    assert(xp && g);
    size_t nxp = poly_pow_linear_mod(0U, (uint64_t)KB_P, &ctx, xp);
    while (nxp < 2) xp[nxp++] = 0U;
    xp[1] = kb_sub(xp[1], 1U);
    nxp = poly_trim(xp, nxp);
    size_t ng = poly_gcd(f_in, nf, xp, nxp, g);
    poly_mod_ctx_free(&ctx);
    free(xp);
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    cz_split_rec(g, ng, &rng, roots, &nroots, max_roots);
    free(g);
    size_t valid = 0;
    for (size_t i = 0; i < nroots; i++) {
        if (poly_eval(f_in, nf, roots[i]) == 0) {
            roots[valid++] = roots[i];
        }
    }
    return valid;
}

#endif /* POSEIDON_N9C_H */
