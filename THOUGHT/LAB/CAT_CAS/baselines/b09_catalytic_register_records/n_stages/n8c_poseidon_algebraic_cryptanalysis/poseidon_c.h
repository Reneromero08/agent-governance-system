#ifndef POSEIDON_C_H
#define POSEIDON_C_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>

/* =========================================================================
 * KoalaBear prime field F_p: p = 2^31 - 2^24 + 1 = 2130706433
 *   p - 1 = 2^24 * 127
 *   Primitive root g = 3
 *   S-box alpha = 3, gcd(3, p-1) = 1, inv3 = (2p - 1)/3 = 1420470955
 *   Extension field F_{p^2} = F_p[u] / (u^2 - 3), beta = 3
 *   Montgomery R = 2^32:
 *     R mod p       = 33554430
 *     R^2 mod p     = 402124772
 *     -p^{-1} mod R = 2130706431 (0x7effffff)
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

/* Montgomery reduction: requires x < P * 2^32 (note 2*P^2 < P*2^32!) */
static inline uint32_t kb_mont_red(uint64_t x) {
    uint32_t m = (uint32_t)x * KB_MONT_INV;
    uint32_t t = (uint32_t)((x + (uint64_t)m * KB_P64) >> 32);
    return (t >= KB_P) ? (t - KB_P) : t;
}

static inline uint32_t kb_to_mont(uint32_t a) {
    return kb_mont_red((uint64_t)a * (uint64_t)KB_MONT_R2);
}

/* Computes a * b * R^{-1} mod P.
 * Note: if b_R = kb_to_mont(b), then kb_mont_mul(a, b_R) == a * b mod P! */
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
    uint32_t b1 = kb_add(kb_add(p1, p1), p1); /* 3 * p1 */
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
 * Frozen 80-bit Grain LFSR + Cauchy MDS + Poseidon1 (width 16, alpha 3)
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
    uint32_t mds_R[16][16];     /* Montgomery-scaled MDS for zero-div matvec */
    uint32_t mds_inv[16][16];
    uint32_t rc[KB_MAX_ROUNDS][16];
} poseidon_ctx_t;

static inline int mat_inv_16(const uint32_t M[16][16], uint32_t inv[16][16]) {
    uint32_t A[16][32];
    for (int i = 0; i < 16; i++) {
        for (int j = 0; j < 16; j++) {
            A[i][j] = M[i][j];
            A[i][16 + j] = (i == j) ? 1U : 0U;
        }
    }
    for (int col = 0; col < 16; col++) {
        int piv = -1;
        for (int r = col; r < 16; r++) {
            if (A[r][col] != 0) { piv = r; break; }
        }
        if (piv < 0) return -1;
        if (piv != col) {
            for (int c = 0; c < 32; c++) {
                uint32_t t = A[col][c]; A[col][c] = A[piv][c]; A[piv][c] = t;
            }
        }
        uint32_t inv_p_R = kb_to_mont(kb_inv(A[col][col]));
        for (int c = 0; c < 32; c++) A[col][c] = kb_mont_mul(A[col][c], inv_p_R);
        for (int r = 0; r < 16; r++) {
            if (r != col && A[r][col] != 0) {
                uint32_t f_R = kb_to_mont(A[r][col]);
                for (int c = 0; c < 32; c++) {
                    A[r][c] = kb_sub(A[r][c], kb_mont_mul(A[col][c], f_R));
                }
            }
        }
    }
    for (int i = 0; i < 16; i++)
        for (int j = 0; j < 16; j++)
            inv[i][j] = A[i][16 + j];
    return 0;
}

static inline void poseidon_init(poseidon_ctx_t *ctx, int rf, int rp) {
    assert(rf > 0 && (rf % 2 == 0) && rp >= 0 && (rf + rp) <= KB_MAX_ROUNDS);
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
    int ok = mat_inv_16(ctx->mds, ctx->mds_inv);
    assert(ok == 0);
    (void)ok;
    grain_lfsr_t g;
    grain_init(&g, rf, rp);
    for (int r = 0; r < ctx->total_rounds; r++) {
        for (int j = 0; j < 16; j++) {
            ctx->rc[r][j] = grain_field_element(&g);
        }
    }
}

/* Zero-division single-reduction Montgomery MDS matvec:
 * tot = sum_{c=0}^{15} (mds[r][c] * 2^32 mod P) * in[c] < 16 * P^2 < 7.27e19.
 * Dividing by R = 2^32 mod P: tot * R^{-1} == (tot >> 32) + kb_mont_red((uint32_t)tot) (mod P)!
 * Since hi = tot >> 32 < 1.693e10 < 8 * P, reducing hi via 2^31 == 2^24 - 1 (mod P) is branchless! */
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
        /* hi < 1.693e10: write hi = q * 2^31 + rem, 2^31 == 2^24 - 1 = 16777215 (mod P) */
        uint64_t hi_red = (hi & 0x7FFFFFFFULL) + (hi >> 31) * 16777215ULL;
        uint32_t hi_mod = (hi_red >= KB_P64) ? (uint32_t)(hi_red - KB_P64) : (uint32_t)hi_red;
        if (hi_mod >= KB_P) hi_mod -= KB_P;
        out[r] = kb_add(hi_mod, lo_red);
    }
}

static inline void poseidon_full_round(const poseidon_ctx_t *ctx, int r, uint32_t st[16]) {
    uint32_t tmp[16];
    const uint32_t *c = ctx->rc[r];
    for (int j = 0; j < 16; j++) {
        tmp[j] = kb_cube(kb_add(st[j], c[j]));
    }
    poseidon_mds_mul_R(ctx->mds_R, tmp, st);
}

static inline void poseidon_partial_round(const poseidon_ctx_t *ctx, int r, uint32_t st[16]) {
    uint32_t tmp[16];
    const uint32_t *c = ctx->rc[r];
    tmp[0] = kb_cube(kb_add(st[0], c[0]));
    for (int j = 1; j < 16; j++) {
        tmp[j] = kb_add(st[j], c[j]);
    }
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
        if (r < half || r >= p_end) {
            poseidon_full_round(ctx, r, st);
        } else {
            poseidon_partial_round(ctx, r, st);
        }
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
 * Precomputed Montgomery-Twiddle Radix-2 NTT over KoalaBear (up to 2^22)
 * Thread-safe after kb_ntt_init()!
 * ========================================================================= */
#define KB_NTT_MAX_LOG 22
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

static inline void kb_ntt_inplace(uint32_t *a, size_t n, int invert) {
    if (n <= 1) return;
    int log_n = 0;
    while (((size_t)1ULL << log_n) < n) log_n++;
    assert(((size_t)1ULL << log_n) == n && log_n <= kb_ntt_initialized_log);

    for (size_t i = 1, j = 0; i < n; i++) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            uint32_t tmp = a[i]; a[i] = a[j]; a[j] = tmp;
        }
    }
    for (int lg = 1; lg <= log_n; lg++) {
        size_t len = (size_t)1ULL << lg;
        size_t half = len >> 1;
        const uint32_t *wtab = invert ? kb_ntt_inv_R[lg] : kb_ntt_fwd_R[lg];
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
    if (invert) {
        uint32_t inv_n_R = kb_to_mont(kb_inv((uint32_t)n));
        for (size_t i = 0; i < n; i++) a[i] = kb_mont_mul(a[i], inv_n_R);
    }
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
    size_t n = next_pow2(nout);
    uint32_t *fa = (uint32_t *)calloc(n, sizeof(uint32_t));
    uint32_t *fb = (uint32_t *)calloc(n, sizeof(uint32_t));
    assert(fa && fb);
    memcpy(fa, a, na * sizeof(uint32_t));
    memcpy(fb, b, nb * sizeof(uint32_t));
    kb_ntt_inplace(fa, n, 0);
    kb_ntt_inplace(fb, n, 0);
    for (size_t i = 0; i < n; i++) fa[i] = kb_mul(fa[i], fb[i]);
    kb_ntt_inplace(fa, n, 1);
    memcpy(out, fa, nout * sizeof(uint32_t));
    free(fa);
    free(fb);
    return poly_trim(out, nout);
}

static inline void poly_inv_mod_xm(const uint32_t *f, size_t nf, size_t m, uint32_t *out) {
    assert(nf > 0 && f[0] != 0 && m > 0);
    size_t cap = next_pow2(m);
    uint32_t *g = (uint32_t *)calloc(cap * 2, sizeof(uint32_t));
    uint32_t *fg = (uint32_t *)calloc(cap * 2, sizeof(uint32_t));
    uint32_t *ftmp = (uint32_t *)calloc(cap * 2, sizeof(uint32_t));
    assert(g && fg && ftmp);
    g[0] = kb_inv(f[0]);
    for (size_t k = 1; k < m; k <<= 1) {
        size_t k2 = k << 1;
        size_t n = k2 << 1;
        size_t flen = (nf < k2) ? nf : k2;
        memset(ftmp, 0, n * sizeof(uint32_t));
        memcpy(ftmp, f, flen * sizeof(uint32_t));
        memset(fg, 0, n * sizeof(uint32_t));
        memcpy(fg, g, k * sizeof(uint32_t));
        kb_ntt_inplace(ftmp, n, 0);
        kb_ntt_inplace(fg, n, 0);
        for (size_t i = 0; i < n; i++) {
            uint32_t fgR = kb_to_mont(fg[i]);
            uint32_t prod = kb_mont_mul(ftmp[i], fgR);
            uint32_t factor = kb_sub(2U, prod);
            fg[i] = kb_mont_mul(factor, fgR);
        }
        kb_ntt_inplace(fg, n, 1);
        memcpy(g, fg, k2 * sizeof(uint32_t));
    }
    memcpy(out, g, m * sizeof(uint32_t));
    free(g); free(fg); free(ftmp);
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
                for (size_t j = 0; j < nb; j++) {
                    r[base + j] = kb_sub(r[base + j], kb_mont_mul(b[j], qR));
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
 * Fast Half-GCD (O(n log^2 n)) for huge-degree polynomial GCD over F_p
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
    return C;
}

static inline hgcd_mat_t poly_hgcd_rec(poly_t a, poly_t b) {
    uint32_t one = 1U;
    size_t da = (a.n > 0) ? (a.n - 1) : 0;
    size_t m = (da + 1) / 2;
    if (b.n == 0 || (b.n - 1) < m) {
        hgcd_mat_t I = { poly_new(&one, 1), {NULL,0}, {NULL,0}, poly_new(&one, 1) };
        return I;
    }
    if (da <= 256) {
        poly_t r0 = poly_new(a.p, a.n);
        poly_t r1 = poly_new(b.p, b.n);
        hgcd_mat_t M = { poly_new(&one, 1), {NULL,0}, {NULL,0}, poly_new(&one, 1) };
        while (r1.n > 0 && (r1.n - 1) >= m) {
            size_t nq = (r0.n >= r1.n) ? (r0.n - r1.n + 1) : 1;
            uint32_t *qbuf = (uint32_t *)malloc(nq * sizeof(uint32_t));
            uint32_t *rbuf = (uint32_t *)malloc(r1.n * sizeof(uint32_t));
            size_t nq_out = 0, nr_out = 0;
            poly_divmod(r0.p, r0.n, r1.p, r1.n, qbuf, &nq_out, rbuf, &nr_out);
            poly_t q = { qbuf, nq_out };
            poly_t r2 = { rbuf, nr_out };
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
    hgcd_mat_t R = poly_hgcd_rec(a0, b0);
    poly_free(&a0); poly_free(&b0);

    poly_t t1 = poly_mul_t(R.m00, a), t2 = poly_mul_t(R.m01, b);
    poly_t c = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
    t1 = poly_mul_t(R.m10, a); t2 = poly_mul_t(R.m11, b);
    poly_t d = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);

    if (d.n == 0 || (d.n - 1) < m) {
        poly_free(&c); poly_free(&d);
        return R;
    }
    size_t nq = (c.n >= d.n) ? (c.n - d.n + 1) : 1;
    uint32_t *qbuf = (uint32_t *)malloc(nq * sizeof(uint32_t));
    uint32_t *ebuf = (uint32_t *)malloc(d.n * sizeof(uint32_t));
    size_t nq_out = 0, ne_out = 0;
    poly_divmod(c.p, c.n, d.p, d.n, qbuf, &nq_out, ebuf, &ne_out);
    poly_t q = { qbuf, nq_out };
    poly_t e = { ebuf, ne_out };
    poly_free(&c);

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
    size_t dd = d.n - 1;
    size_t l = 2 * m - dd;
    poly_t d0 = poly_shift_right(d, l);
    poly_t e0 = poly_shift_right(e, l);
    hgcd_mat_t S = poly_hgcd_rec(d0, e0);
    poly_free(&d0); poly_free(&e0);
    poly_free(&d); poly_free(&e);

    hgcd_mat_t SR = hgcd_mat_mul(S, R);
    hgcd_mat_free(&S);
    hgcd_mat_free(&R);
    return SR;
}

static inline size_t poly_gcd(const uint32_t *a_in, size_t na, const uint32_t *b_in, size_t nb, uint32_t *out) {
    poly_t a = poly_new(a_in, na);
    poly_t b = poly_new(b_in, nb);
    if (a.n < b.n) { poly_t t = a; a = b; b = t; }
    while (b.n > 0) {
        if (a.n <= 512) {
            uint32_t *rbuf = (uint32_t *)malloc(b.n * sizeof(uint32_t));
            size_t nr = 0;
            poly_divmod(a.p, a.n, b.p, b.n, NULL, NULL, rbuf, &nr);
            poly_free(&a);
            a = b;
            b.p = rbuf; b.n = nr;
        } else {
            size_t da = a.n - 1;
            size_t db = b.n - 1;
            if (db < (da + 1) / 2) {
                uint32_t *rbuf = (uint32_t *)malloc(b.n * sizeof(uint32_t));
                size_t nr = 0;
                poly_divmod(a.p, a.n, b.p, b.n, NULL, NULL, rbuf, &nr);
                poly_free(&a);
                a = b;
                b.p = rbuf; b.n = nr;
            } else {
                hgcd_mat_t M = poly_hgcd_rec(a, b);
                poly_t t1 = poly_mul_t(M.m00, a), t2 = poly_mul_t(M.m01, b);
                poly_t c = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
                t1 = poly_mul_t(M.m10, a); t2 = poly_mul_t(M.m11, b);
                poly_t d = poly_add_t(t1, t2); poly_free(&t1); poly_free(&t2);
                hgcd_mat_free(&M);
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
    }
    if (a.n > 0) {
        uint32_t inv_lc_R = kb_to_mont(kb_inv(a.p[a.n - 1]));
        for (size_t i = 0; i < a.n; i++) out[i] = kb_mont_mul(a.p[i], inv_lc_R);
    }
    size_t res_n = a.n;
    poly_free(&a); poly_free(&b);
    return res_n;
}

/* =========================================================================
 * Exact Zero-Division Montgomery Scalar Resultant Res(a, b) in F_p
 * ========================================================================= */
static inline uint32_t poly_resultant_scalar(const uint32_t *a_in, size_t na,
                                             const uint32_t *b_in, size_t nb,
                                             uint32_t *scratch_a, uint32_t *scratch_b) {
    na = poly_trim(a_in, na);
    nb = poly_trim(b_in, nb);
    if (na == 0 || nb == 0) return 0;
    memcpy(scratch_a, a_in, na * sizeof(uint32_t));
    memcpy(scratch_b, b_in, nb * sizeof(uint32_t));
    uint32_t *a = scratch_a, *b = scratch_b;
    uint32_t res = 1;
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
        for (size_t i = da; i >= db; i--) {
            uint32_t c = a[i];
            if (c != 0) {
                uint32_t coef_R = kb_to_mont(kb_mont_mul(c, inv_lc_R));
                uint32_t *ap = a + (i - db);
                for (size_t j = 0; j < db; j++) {
                    ap[j] = kb_sub(ap[j], kb_mont_mul(b[j], coef_R));
                }
                a[i] = 0;
            }
            if (i == db) break;
        }
        size_t nr = poly_trim(a, db);
        if (nr == 0) return 0;
        size_t dr = nr - 1;
        res = kb_mul(res, kb_pow(lc_b, da - dr));
        if ((da & 1) && (db & 1)) res = kb_neg(res);
        uint32_t *tp = a; a = b; b = tp;
        na = nb; nb = nr;
    }
    if (nb == 0) return 0;
    return kb_mul(res, kb_pow(b[0], na - 1));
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

#endif /* POSEIDON_C_H */
