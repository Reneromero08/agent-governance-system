/*
 * cm_batch_bench.c
 *
 * Executable C99 (-std=c99 -O3 -Wall -Wextra -Werror) TreeEval benchmark and
 * exact SHA-256 dirty-tape verifier attacking Cook-Mertz's F_q batch-interpolation
 * bottleneck across:
 *   1. Cook-Mertz 3-register univariate F_q (with in-place scalar conjugation,
 *      both k=m bit-level and k<m register-packed sub-words)
 *   2. Multivariate Reed-Muller / Torus interpolation over small fields F_q^r
 *   3. CRT / Composite-Ring batching over Z_6 (S_0 = {0,1,3,4}) and Z_{p1*p2}
 *   4. Non-Commutative Group-Algebra / Matrix batching:
 *      A_5^m (Barrington), SL_2(F_5)^m, and Heisenberg H_3(F_2)^m
 *
 * Includes exact FIPS 180-4 SHA-256 dirty-tape restoration checks and negative
 * controls (dropping 1 evaluation point, corrupting 1 dirty-tape bit, zero-divisor
 * Vandermonde failure, and Heisenberg nilpotency class-2 obstruction).
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* 1. Exact FIPS 180-4 SHA-256 Implementation                                */
/* ========================================================================= */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} sha256_ctx;

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(sha256_ctx *ctx, const uint8_t data[64]) {
    uint32_t m[64];
    for (int i = 0; i < 16; ++i) {
        m[i] = ((uint32_t)data[i * 4] << 24) |
               ((uint32_t)data[i * 4 + 1] << 16) |
               ((uint32_t)data[i * 4 + 2] << 8) |
               ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(m[i - 15], 7) ^ rotr32(m[i - 15], 18) ^ (m[i - 15] >> 3);
        uint32_t s1 = rotr32(m[i - 2], 17) ^ rotr32(m[i - 2], 19) ^ (m[i - 2] >> 10);
        m[i] = m[i - 16] + s0 + m[i - 7] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + m[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void sha256_init(sha256_ctx *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(sha256_ctx *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(sha256_ctx *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->data[i++] = 0x80u;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00u;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00u;
    ctx->bitlen += (uint64_t)ctx->datalen * 8u;
    for (int j = 7; j >= 0; --j) {
        ctx->data[56 + (7 - j)] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffu);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; ++j) {
        hash[j * 4]     = (uint8_t)((ctx->state[j] >> 24) & 0xffu);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xffu);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xffu);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xffu);
    }
}

static void sha256_hex(const void *buf, size_t len, char out_hex[65]) {
    sha256_ctx ctx;
    uint8_t h[32];
    sha256_init(&ctx);
    sha256_update(&ctx, (const uint8_t *)buf, len);
    sha256_final(&ctx, h);
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        out_hex[i * 2]     = HEX[h[i] >> 4];
        out_hex[i * 2 + 1] = HEX[h[i] & 0x0fu];
    }
    out_hex[64] = '\0';
}

/* ========================================================================= */
/* 2. Deterministic PRNG & Prime Field Arithmetic F_p                        */
/* ========================================================================= */

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;

static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static inline int fp_add(int a, int b, int p) {
    int s = a + b;
    return (s >= p) ? (s - p) : s;
}

static inline int fp_sub(int a, int b, int p) {
    int s = a - b;
    return (s < 0) ? (s + p) : s;
}

static inline int fp_mul(int a, int b, int p) {
    return (int)(((int64_t)a * (int64_t)b) % p);
}

static int fp_inv(int a, int p) {
    /* Extended Euclidean algorithm: works for any modulus p (prime or composite) */
    int t = 0, newt = 1;
    int r = p, newr = ((a % p) + p) % p;
    while (newr != 0) {
        int q = r / newr;
        int tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    if (r != 1) return -1; /* Not invertible (zero-divisor)! */
    if (t < 0) t += p;
    return t;
}

static int next_prime(int n) {
    if (n <= 2) return 2;
    int x = (n % 2 == 0) ? n + 1 : n;
    for (;;) {
        int ok = 1;
        for (int d = 3; d * d <= x; d += 2) {
            if (x % d == 0) { ok = 0; break; }
        }
        if (ok) return x;
        x += 2;
    }
}

static int ceil_log2(int n) {
    int b = 0, v = 1;
    while (v < n) { v <<= 1; ++b; }
    return b;
}

/* ========================================================================= */
/* 3. TreeEval Instance Representation                                       */
/* ========================================================================= */

#define MAX_DEPTH 6
#define MAX_NODES 128
#define MAX_M 32

typedef enum {
    GATE_LOOKUP = 0,      /* Arbitrary lookup table (m <= 4), full multilinear ext */
    GATE_FULL_DEG2M = 1,  /* Exact degree-2m non-degenerate gate for large m <= 32 */
    GATE_AND_M = 2        /* Componentwise AND_m (degree 2) */
} gate_type_t;

typedef struct {
    int d;                /* Tree depth (root at 1, leaves at [2^d .. 2^{d+1}-1]) */
    int m;                /* Word size in bits */
    gate_type_t gtype;
    uint32_t leaf_val[MAX_NODES];
    /* For GATE_LOOKUP (m <= 4): table[u][(x << m) | y] in [0, 2^m - 1] */
    uint8_t lookup[MAX_NODES][256];
    /* For GATE_FULL_DEG2M: per-node random bitmasks a_u, b_u, c_u */
    uint32_t mask_a[MAX_NODES];
    uint32_t mask_b[MAX_NODES];
    uint32_t mask_c[MAX_NODES];
} tree_inst_t;

static void init_tree(tree_inst_t *T, int d, int m, gate_type_t gtype, uint64_t seed) {
    memset(T, 0, sizeof(*T));
    T->d = d;
    T->m = m;
    T->gtype = gtype;
    rng_state = seed;
    int first_leaf = 1 << d;
    int total_nodes = (1 << (d + 1)) - 1;
    uint32_t wmask = (m == 32) ? 0xffffffffu : ((1u << m) - 1u);

    for (int u = first_leaf; u <= total_nodes; ++u) {
        T->leaf_val[u] = (uint32_t)(xorshift64() & wmask);
    }
    for (int u = 1; u < first_leaf; ++u) {
        if (gtype == GATE_LOOKUP) {
            int tbl_sz = 1 << (2 * m);
            for (int idx = 0; idx < tbl_sz; ++idx) {
                T->lookup[u][idx] = (uint8_t)(xorshift64() & wmask);
            }
        } else {
            T->mask_a[u] = (uint32_t)(xorshift64() & wmask);
            T->mask_b[u] = (uint32_t)(xorshift64() & wmask);
            T->mask_c[u] = (uint32_t)(xorshift64() & wmask);
            if (T->mask_c[u] == 0) T->mask_c[u] = 1u;
        }
    }
}

/* Exact Boolean ground truth evaluation of f_u(x, y) */
static uint32_t eval_gate_bool(const tree_inst_t *T, int u, uint32_t x, uint32_t y) {
    int m = T->m;
    if (T->gtype == GATE_LOOKUP) {
        return T->lookup[u][(x << m) | y];
    } else if (T->gtype == GATE_AND_M) {
        return x & y;
    } else {
        /* GATE_FULL_DEG2M:
         * bit j = (x_j & y_j) XOR (c_j & prod_{i=0}^{m-1} (x_i == a_i) & (y_i == b_i))
         * Over any field F_p, prod_i (a_i ? x_i : 1 - x_i)(b_i ? y_i : 1 - y_i)
         * has exact total degree 2m!
         */
        uint32_t res = x & y;
        if (x == T->mask_a[u] && y == T->mask_b[u]) {
            res ^= T->mask_c[u];
        }
        return res;
    }
}

static uint32_t eval_tree_truth(const tree_inst_t *T, int u) {
    if (u >= (1 << T->d)) return T->leaf_val[u];
    uint32_t L = eval_tree_truth(T, 2 * u);
    uint32_t R = eval_tree_truth(T, 2 * u + 1);
    return eval_gate_bool(T, u, L, R);
}

/* ========================================================================= */
/* 4. Arithmetization of f_u over F_p (both bit-level k=m and packed k<m)    */
/* ========================================================================= */

/* Bit-level multilinear extension over F_p (or Z_n): k = m, b = 1 */
static void eval_gate_fp_bitlevel(const tree_inst_t *T, int u,
                                  const int *x, const int *y, int *out, int p) {
    int m = T->m;
    if (T->gtype == GATE_AND_M) {
        for (int j = 0; j < m; ++j) {
            out[j] = fp_mul(x[j], y[j], p);
        }
        return;
    }
    if (T->gtype == GATE_FULL_DEG2M) {
        int ind = 1;
        for (int i = 0; i < m; ++i) {
            int fx = ((T->mask_a[u] >> i) & 1u) ? x[i] : fp_sub(1, x[i], p);
            int fy = ((T->mask_b[u] >> i) & 1u) ? y[i] : fp_sub(1, y[i], p);
            ind = fp_mul(ind, fp_mul(fx, fy, p), p);
        }
        for (int j = 0; j < m; ++j) {
            int xy = fp_mul(x[j], y[j], p);
            if ((T->mask_c[u] >> j) & 1u) {
                /* XOR of two bits u, v in F_p is u + v - 2 u v */
                /* Note: since ind is nonzero ONLY when x==a, y==b, we know xy_at_ab! */
                int ab_j = (int)(((T->mask_a[u] >> j) & 1u) & ((T->mask_b[u] >> j) & 1u));
                /* If ab_j == 1, flipping bit j subtracts ind; if 0, adds ind */
                out[j] = ab_j ? fp_sub(xy, ind, p) : fp_add(xy, ind, p);
            } else {
                out[j] = xy;
            }
        }
        return;
    }
    /* GATE_LOOKUP: exact multilinear extension over {0,1}^{2m} */
    for (int j = 0; j < m; ++j) out[j] = 0;
    int tbl_sz = 1 << (2 * m);
    for (int idx = 0; idx < tbl_sz; ++idx) {
        int vx = idx >> m;
        int vy = idx & ((1 << m) - 1);
        int w = 1;
        for (int i = 0; i < m; ++i) {
            int fx = ((vx >> i) & 1) ? x[i] : fp_sub(1, x[i], p);
            int fy = ((vy >> i) & 1) ? y[i] : fp_sub(1, y[i], p);
            w = fp_mul(w, fp_mul(fx, fy, p), p);
            if (w == 0) break;
        }
        if (w != 0) {
            uint8_t val = T->lookup[u][idx];
            for (int j = 0; j < m; ++j) {
                if ((val >> j) & 1u) {
                    out[j] = fp_add(out[j], w, p);
                }
            }
        }
    }
}

/* Register-packed Lagrange extension over F_p: k sub-words of b = m/k bits */
static void eval_gate_fp_packed(const tree_inst_t *T, int u, int k, int b,
                                const int *x, const int *y, int *out, int p) {
    /* Only used for GATE_LOOKUP with small m (e.g. m=4, k=2, b=2) */
    int Bvals = 1 << b;
    /* Precompute 1D Lagrange basis L_a(val) for a in [0..Bvals-1] */
    int lx[MAX_M][16], ly[MAX_M][16];
    for (int c = 0; c < k; ++c) {
        for (int a = 0; a < Bvals; ++a) {
            int numx = 1, numy = 1, den = 1;
            for (int r = 0; r < Bvals; ++r) {
                if (r == a) continue;
                numx = fp_mul(numx, fp_sub(x[c], r, p), p);
                numy = fp_mul(numy, fp_sub(y[c], r, p), p);
                den  = fp_mul(den,  fp_sub(a, r, p), p);
            }
            int invd = fp_inv(den, p);
            lx[c][a] = fp_mul(numx, invd, p);
            ly[c][a] = fp_mul(numy, invd, p);
        }
    }
    for (int c = 0; c < k; ++c) out[c] = 0;
    int m = T->m;
    int tbl_sz = 1 << (2 * m);
    int bmask = Bvals - 1;
    for (int idx = 0; idx < tbl_sz; ++idx) {
        int vx = idx >> m;
        int vy = idx & ((1 << m) - 1);
        int w = 1;
        for (int c = 0; c < k; ++c) {
            int ax = (vx >> (c * b)) & bmask;
            int ay = (vy >> (c * b)) & bmask;
            w = fp_mul(w, fp_mul(lx[c][ax], ly[c][ay], p), p);
            if (w == 0) break;
        }
        if (w != 0) {
            uint8_t val = T->lookup[u][idx];
            for (int c = 0; c < k; ++c) {
                int av = (val >> (c * b)) & bmask;
                if (av != 0) {
                    out[c] = fp_add(out[c], fp_mul(av, w, p), p);
                }
            }
        }
    }
}

/* ========================================================================= */
/* 5. Mechanism 1: Cook-Mertz 3-Register Univariate F_p (k=m and packed k<m) */
/* ========================================================================= */

typedef struct {
    const tree_inst_t *T;
    int k;
    int b;
    int p;
    int N;                  /* Number of evaluation points */
    int pts[256];           /* Nonzero evaluation points t_1..t_N */
    int lam[256];           /* Lagrange weights at t=0 */
    int delta[257];         /* Telescopic shifts s_i - s_{i-1} */
    int delta_inv[257];
    uint64_t total_calls;
    uint64_t leaf_calls;
} cm_ctx_t;

static void cm_init_ctx(cm_ctx_t *C, const tree_inst_t *T, int k, int p, int N_override) {
    memset(C, 0, sizeof(*C));
    C->T = T;
    C->k = k;
    C->b = T->m / k;
    C->p = p;
    int D = (T->gtype == GATE_AND_M) ? 2 : (2 * k * ((1 << C->b) - 1));
    C->N = (N_override > 0) ? N_override : (D + 1);
    for (int i = 0; i < C->N; ++i) {
        C->pts[i] = i + 1; /* 1, 2, ..., N in F_p^* */
    }
    for (int i = 0; i < C->N; ++i) {
        int num = 1, den = 1;
        for (int j = 0; j < C->N; ++j) {
            if (j == i) continue;
            num = fp_mul(num, fp_sub(0, C->pts[j], p), p);
            den = fp_mul(den, fp_sub(C->pts[i], C->pts[j], p), p);
        }
        C->lam[i] = fp_mul(num, fp_inv(den, p), p);
    }
    int prev_s = 0;
    for (int i = 0; i < C->N; ++i) {
        int s = fp_inv(C->pts[i], p);
        C->delta[i] = fp_sub(s, prev_s, p);
        C->delta_inv[i] = fp_inv(C->delta[i], p);
        prev_s = s;
    }
    C->delta[C->N] = fp_sub(0, prev_s, p);
    C->delta_inv[C->N] = fp_inv(C->delta[C->N], p);
}

static void reg_scale(int *R, int k, int scalar, int p) {
    for (int j = 0; j < k; ++j) R[j] = fp_mul(R[j], scalar, p);
}

static void cm_eval_rec(cm_ctx_t *C, int u, int *A, int *B, int *Creg) {
    C->total_calls++;
    int k = C->k, b = C->b, p = C->p;
    if (u >= (1 << C->T->d)) {
        C->leaf_calls++;
        uint32_t v = C->T->leaf_val[u];
        int bmask = (1 << b) - 1;
        for (int j = 0; j < k; ++j) {
            int sub = (int)((v >> (j * b)) & (uint32_t)bmask);
            A[j] = fp_add(A[j], sub, p);
        }
        return;
    }

    int tx[MAX_M], ty[MAX_M], fval[MAX_M];
    for (int i = 0; i < C->N; ++i) {
        int d = C->delta[i], dinv = C->delta_inv[i];
        /* B <- B + delta_i * v_L via in-place scalar conjugation */
        reg_scale(B, k, dinv, p);
        cm_eval_rec(C, 2 * u, B, A, Creg);
        reg_scale(B, k, d, p);

        /* Creg <- Creg + delta_i * v_R */
        reg_scale(Creg, k, dinv, p);
        cm_eval_rec(C, 2 * u + 1, Creg, A, B);
        reg_scale(Creg, k, d, p);

        /* Evaluate f_u(t_i * B, t_i * Creg) */
        int ti = C->pts[i];
        for (int j = 0; j < k; ++j) {
            tx[j] = fp_mul(ti, B[j], p);
            ty[j] = fp_mul(ti, Creg[j], p);
        }
        if (b == 1) {
            eval_gate_fp_bitlevel(C->T, u, tx, ty, fval, p);
        } else {
            eval_gate_fp_packed(C->T, u, k, b, tx, ty, fval, p);
        }
        int li = C->lam[i];
        for (int j = 0; j < k; ++j) {
            A[j] = fp_add(A[j], fp_mul(li, fval[j], p), p);
        }
    }

    /* Restore B and Creg */
    int d = C->delta[C->N], dinv = C->delta_inv[C->N];
    reg_scale(B, k, dinv, p);
    cm_eval_rec(C, 2 * u, B, A, Creg);
    reg_scale(B, k, d, p);

    reg_scale(Creg, k, dinv, p);
    cm_eval_rec(C, 2 * u + 1, Creg, A, B);
    reg_scale(Creg, k, d, p);
}

/* ========================================================================= */
/* 6. Mechanism 1(ii): Multivariate Torus Interpolation over Small F_q^r     */
/* ========================================================================= */

typedef struct {
    const tree_inst_t *T;
    int p;
    int r;              /* Number of variable blocks (split 2m into r blocks) */
    int qm1;            /* p - 1 */
    int total_pts;      /* (p-1)^r */
    int lam1d[16];      /* 1D Lagrange weights on F_p^* */
    int drop_last;      /* Negative control: drop 1 point from torus */
    uint64_t total_calls;
} mv_ctx_t;

static void mv_init_ctx(mv_ctx_t *M, const tree_inst_t *T, int p, int r, int drop_last) {
    memset(M, 0, sizeof(*M));
    M->T = T;
    M->p = p;
    M->r = r;
    M->qm1 = p - 1;
    M->drop_last = drop_last;
    int tot = 1;
    for (int i = 0; i < r; ++i) tot *= (p - 1);
    M->total_pts = tot;
    for (int a = 1; a < p; ++a) {
        int num = 1, den = 1;
        for (int b = 1; b < p; ++b) {
            if (b == a) continue;
            num = fp_mul(num, fp_sub(0, b, p), p);
            den = fp_mul(den, fp_sub(a, b, p), p);
        }
        M->lam1d[a] = fp_mul(num, fp_inv(den, p), p);
    }
}

/* Helper: scale coordinate subset of B/Creg according to r-variable assignment */
static void mv_eval_rec(mv_ctx_t *M, int u, int *A, int *B, int *Creg) {
    M->total_calls++;
    int m = M->T->m, p = M->p;
    if (u >= (1 << M->T->d)) {
        uint32_t v = M->T->leaf_val[u];
        for (int j = 0; j < m; ++j) {
            A[j] = fp_add(A[j], (int)((v >> j) & 1u), p);
        }
        return;
    }

    /* Partition the 2m variables (m in B, m in Creg) into r blocks of size d_j = 2m/r.
     * Note: for each coordinate j in [0..m-1], block_L[j] is its variable index in [0..r-1],
     * and block_R[j] is its variable index in [0..r-1].
     * Using per-point uncompute/recompute for clarity of torus point count:
     * Wait: we can also do Gray-code / telescopic updates! Let's track exact torus points
     * and scale per-coordinate so each torus point needs only 1 Left + 1 Right update
     * when its L/R block changes! For simplicity and exactness, we track prev_tL[j], prev_tR[j].
     */
    int block_L[MAX_M], block_R[MAX_M];
    int blk_sz = (2 * m + M->r - 1) / M->r;
    for (int j = 0; j < m; ++j) {
        block_L[j] = j / blk_sz;
        block_R[j] = (m + j) / blk_sz;
        if (block_L[j] >= M->r) block_L[j] = M->r - 1;
        if (block_R[j] >= M->r) block_R[j] = M->r - 1;
    }

    int tx[MAX_M], ty[MAX_M], fval[MAX_M];
    int limit = M->drop_last ? (M->total_pts - 1) : M->total_pts;
    for (int idx = 0; idx < limit; ++idx) {
        int t[16];
        int tmp = idx;
        int w = 1;
        for (int j = 0; j < M->r; ++j) {
            t[j] = (tmp % M->qm1) + 1;
            tmp /= M->qm1;
            w = fp_mul(w, M->lam1d[t[j]], p);
        }
        /* Scale B[j] by t[block_L[j]], add v_L, evaluate, subtract v_L, unscale */
        for (int j = 0; j < m; ++j) B[j] = fp_mul(B[j], t[block_L[j]], p);
        mv_eval_rec(M, 2 * u, B, A, Creg); /* B now holds t_L * B0 + v_L */

        for (int j = 0; j < m; ++j) Creg[j] = fp_mul(Creg[j], t[block_R[j]], p);
        mv_eval_rec(M, 2 * u + 1, Creg, A, B); /* Creg now holds t_R * C0 + v_R */

        for (int j = 0; j < m; ++j) { tx[j] = B[j]; ty[j] = Creg[j]; }
        eval_gate_fp_bitlevel(M->T, u, tx, ty, fval, p);
        for (int j = 0; j < m; ++j) {
            A[j] = fp_add(A[j], fp_mul(w, fval[j], p), p);
        }

        /* Uncompute Creg: negate, add v_R, negate -> Creg - v_R, then divide by t_R */
        reg_scale(Creg, m, p - 1, p);
        mv_eval_rec(M, 2 * u + 1, Creg, A, B);
        reg_scale(Creg, m, p - 1, p);
        for (int j = 0; j < m; ++j) Creg[j] = fp_mul(Creg[j], fp_inv(t[block_R[j]], p), p);

        /* Uncompute B */
        reg_scale(B, m, p - 1, p);
        mv_eval_rec(M, 2 * u, B, A, Creg);
        reg_scale(B, m, p - 1, p);
        for (int j = 0; j < m; ++j) B[j] = fp_mul(B[j], fp_inv(t[block_L[j]], p), p);
    }
}

/* ========================================================================= */
/* 7. Mechanism 2: CRT / Composite-Ring Z_6 (S_0 = {0,1,3,4}) & Z_{p1*p2}    */
/* ========================================================================= */

/* Z_6 Gray-code catalytic evaluator for AND_m (packing 2 bits per Z_6 elem via S_0) */
typedef struct {
    const tree_inst_t *T;
    int k; /* m / 2 elements of Z_6 */
    uint64_t total_calls;
} z6_ctx_t;

/* Map 2 bits (b0, b1) -> S_0 = {0, 1, 3, 4} in Z_6:
 * z mod 2 = b0, z mod 3 = b1:
 * (0,0)->0, (1,1)->1, (1,0)->3, (0,1)->4 */
static inline int bits_to_s0(int b0, int b1) {
    static const int MAP[2][2] = { {0, 4}, {3, 1} };
    return MAP[b0 & 1][b1 & 1];
}

static void z6_and_eval_rec(z6_ctx_t *Z, int u, int *A, int *B, int *Creg) {
    Z->total_calls++;
    int k = Z->k;
    if (u >= (1 << Z->T->d)) {
        uint32_t v = Z->T->leaf_val[u];
        for (int j = 0; j < k; ++j) {
            int b0 = (int)((v >> (2 * j)) & 1u);
            int b1 = (int)((v >> (2 * j + 1)) & 1u);
            A[j] = (A[j] + bits_to_s0(b0, b1)) % 6;
        }
        return;
    }
    /* Gray-code walk on (s_L, s_R) in {(0,0), (1,0), (1,1), (0,1)} with weights +1, -1, +1, -1:
     * (B0+vL)(C0+vR) - (B0+vL)C0 - B0(C0+vR) + B0*C0 = vL*vR (mod 6)
     * Total calls per internal node = 4 (2 Left, 2 Right)!
     */
    /* (0,0): + B0 * C0 */
    for (int j = 0; j < k; ++j) A[j] = (A[j] + B[j] * Creg[j]) % 6;

    /* (0,0) -> (1,0): B <- B + vL, then - B * C0 */
    z6_and_eval_rec(Z, 2 * u, B, A, Creg);
    for (int j = 0; j < k; ++j) A[j] = (A[j] + 6 - (B[j] * Creg[j]) % 6) % 6;

    /* (1,0) -> (1,1): C <- C + vR, then + B * C */
    z6_and_eval_rec(Z, 2 * u + 1, Creg, A, B);
    for (int j = 0; j < k; ++j) A[j] = (A[j] + B[j] * Creg[j]) % 6;

    /* (1,1) -> (0,1): B <- B - vL (via negate, add, negate), then - B0 * C */
    for (int j = 0; j < k; ++j) B[j] = (6 - B[j]) % 6;
    z6_and_eval_rec(Z, 2 * u, B, A, Creg);
    for (int j = 0; j < k; ++j) B[j] = (6 - B[j]) % 6;
    for (int j = 0; j < k; ++j) A[j] = (A[j] + 6 - (B[j] * Creg[j]) % 6) % 6;

    /* (0,1) -> (0,0): C <- C - vR */
    for (int j = 0; j < k; ++j) Creg[j] = (6 - Creg[j]) % 6;
    z6_and_eval_rec(Z, 2 * u + 1, Creg, A, B);
    for (int j = 0; j < k; ++j) Creg[j] = (6 - Creg[j]) % 6;
}

/* Large-prime CRT Z_{p1*p2} (p1, p2 >= 2m+2): packs 2 bits per ring element */
typedef struct {
    const tree_inst_t *T;
    int p1, p2, modn;
    int N;
    int pts[128];
    int lam[128];
    int delta[129];
    int delta_inv[129];
    uint64_t total_calls;
} crt_ctx_t;

static int crt_init_ctx(crt_ctx_t *C, const tree_inst_t *T, int p1, int p2) {
    memset(C, 0, sizeof(*C));
    C->T = T;
    C->p1 = p1;
    C->p2 = p2;
    C->modn = p1 * p2;
    int D = 2 * T->m;
    C->N = D + 1;
    /* Find N units in Z_{p1*p2} whose pairwise differences are ALL units!
     * This is possible iff min(p1, p2) >= N + 1 = D + 2! */
    int found = 0;
    for (int cand = 1; cand < C->modn && found < C->N; ++cand) {
        if (fp_inv(cand, C->modn) < 0) continue;
        int ok = 1;
        for (int j = 0; j < found; ++j) {
            if (fp_inv(fp_sub(cand, C->pts[j], C->modn), C->modn) < 0) {
                ok = 0;
                break;
            }
        }
        if (ok) C->pts[found++] = cand;
    }
    if (found < C->N) return 0; /* Zero-divisor Vandermonde obstruction! */

    for (int i = 0; i < C->N; ++i) {
        int num = 1, den = 1;
        for (int j = 0; j < C->N; ++j) {
            if (j == i) continue;
            num = fp_mul(num, fp_sub(0, C->pts[j], C->modn), C->modn);
            den = fp_mul(den, fp_sub(C->pts[i], C->pts[j], C->modn), C->modn);
        }
        int invd = fp_inv(den, C->modn);
        if (invd < 0) return 0;
        C->lam[i] = fp_mul(num, invd, C->modn);
    }
    int prev_s = 0;
    for (int i = 0; i < C->N; ++i) {
        int s = fp_inv(C->pts[i], C->modn);
        C->delta[i] = fp_sub(s, prev_s, C->modn);
        C->delta_inv[i] = fp_inv(C->delta[i], C->modn);
        if (C->delta_inv[i] < 0) return 0;
        prev_s = s;
    }
    C->delta[C->N] = fp_sub(0, prev_s, C->modn);
    C->delta_inv[C->N] = fp_inv(C->delta[C->N], C->modn);
    return (C->delta_inv[C->N] >= 0);
}

static void crt_eval_rec(crt_ctx_t *C, int u, int *A, int *B, int *Creg) {
    C->total_calls++;
    int m = C->T->m, modn = C->modn;
    if (u >= (1 << C->T->d)) {
        uint32_t v = C->T->leaf_val[u];
        for (int j = 0; j < m; ++j) {
            A[j] = fp_add(A[j], (int)((v >> j) & 1u), modn);
        }
        return;
    }
    int tx[MAX_M], ty[MAX_M], fval[MAX_M];
    for (int i = 0; i < C->N; ++i) {
        int d = C->delta[i], dinv = C->delta_inv[i];
        reg_scale(B, m, dinv, modn);
        crt_eval_rec(C, 2 * u, B, A, Creg);
        reg_scale(B, m, d, modn);

        reg_scale(Creg, m, dinv, modn);
        crt_eval_rec(C, 2 * u + 1, Creg, A, B);
        reg_scale(Creg, m, d, modn);

        int ti = C->pts[i];
        for (int j = 0; j < m; ++j) {
            tx[j] = fp_mul(ti, B[j], modn);
            ty[j] = fp_mul(ti, Creg[j], modn);
        }
        eval_gate_fp_bitlevel(C->T, u, tx, ty, fval, modn);
        int li = C->lam[i];
        for (int j = 0; j < m; ++j) {
            A[j] = fp_add(A[j], fp_mul(li, fval[j], modn), modn);
        }
    }
    int d = C->delta[C->N], dinv = C->delta_inv[C->N];
    reg_scale(B, m, dinv, modn);
    crt_eval_rec(C, 2 * u, B, A, Creg);
    reg_scale(B, m, d, modn);

    reg_scale(Creg, m, dinv, modn);
    crt_eval_rec(C, 2 * u + 1, Creg, A, B);
    reg_scale(Creg, m, d, modn);
}

/* ========================================================================= */
/* 8. Mechanism 3: Non-Commutative Groups: A_5^m, SL_2(F_5)^m, H_3(F_2)^m    */
/* ========================================================================= */

/* 8a. A_5 permutation representation (5 bytes) */
typedef struct { uint8_t p[5]; } perm5_t;

static perm5_t perm5_mul(perm5_t a, perm5_t b) {
    perm5_t r;
    for (int i = 0; i < 5; ++i) r.p[i] = a.p[b.p[i]];
    return r;
}

static perm5_t perm5_inv(perm5_t a) {
    perm5_t r;
    for (int i = 0; i < 5; ++i) r.p[a.p[i]] = (uint8_t)i;
    return r;
}

/* Standard Barrington 5-cycles:
 * sigma = (0 1 2 3 4), tau = (0 2 4 3 1) -> [sigma, tau] = (0 3 1 4 2) (a 5-cycle!) */
static const perm5_t A5_SIGMA = {{1, 2, 3, 4, 0}};
static const perm5_t A5_TAU   = {{2, 0, 4, 1, 3}};

/* Conjugate any 5-cycle gamma to standard sigma: find c such that c * sigma * c^{-1} = target */
static perm5_t find_conj_to_target(perm5_t base, perm5_t target) {
    /* Both are 5-cycles; map orbit of base to orbit of target */
    uint8_t ob[5], ot[5];
    ob[0] = 0; ot[0] = 0;
    for (int i = 1; i < 5; ++i) {
        ob[i] = base.p[ob[i - 1]];
        ot[i] = target.p[ot[i - 1]];
    }
    perm5_t c;
    for (int i = 0; i < 5; ++i) c.p[ob[i]] = ot[i];
    return c;
}

typedef struct {
    const tree_inst_t *T;
    uint64_t total_calls;
} a5_ctx_t;

/* Compute G[j] <- G[j] * (target^{v_u[j]}) for all j in [0..m-1] simultaneously! */
static void a5_and_eval_rec(a5_ctx_t *A, int u, perm5_t *G, perm5_t target) {
    A->total_calls++;
    int m = A->T->m;
    if (u >= (1 << A->T->d)) {
        uint32_t v = A->T->leaf_val[u];
        for (int j = 0; j < m; ++j) {
            if ((v >> j) & 1u) G[j] = perm5_mul(G[j], target);
        }
        return;
    }
    perm5_t comm = perm5_mul(perm5_mul(A5_SIGMA, A5_TAU),
                             perm5_mul(perm5_inv(A5_SIGMA), perm5_inv(A5_TAU)));
    perm5_t c = find_conj_to_target(comm, target);
    perm5_t cinv = perm5_inv(c);
    perm5_t s1 = perm5_mul(perm5_mul(c, A5_SIGMA), cinv);
    perm5_t t1 = perm5_mul(perm5_mul(c, A5_TAU), cinv);
    perm5_t s1_inv = perm5_inv(s1);
    perm5_t t1_inv = perm5_inv(t1);

    /* Exact 4-call Barrington commutator: [s1^L, t1^R] = target^{L & R} */
    a5_and_eval_rec(A, 2 * u,     G, s1);
    a5_and_eval_rec(A, 2 * u + 1, G, t1);
    a5_and_eval_rec(A, 2 * u,     G, s1_inv);
    a5_and_eval_rec(A, 2 * u + 1, G, t1_inv);
}

/* Nested Barrington commutator for a SINGLE 2m-way AND (degree 2m):
 * Evaluates G <- G * target^{prod_{i=lo}^{hi-1} bit_i} with B = 4^{ceil(log2(2m))} calls */
static void a5_and_monomial(const uint8_t *bits, int lo, int hi,
                            perm5_t *G, perm5_t target, uint64_t *calls) {
    if (hi - lo == 1) {
        (*calls)++;
        if (bits[lo]) *G = perm5_mul(*G, target);
        return;
    }
    int mid = lo + (hi - lo) / 2;
    perm5_t comm = perm5_mul(perm5_mul(A5_SIGMA, A5_TAU),
                             perm5_mul(perm5_inv(A5_SIGMA), perm5_inv(A5_TAU)));
    perm5_t c = find_conj_to_target(comm, target);
    perm5_t cinv = perm5_inv(c);
    perm5_t s1 = perm5_mul(perm5_mul(c, A5_SIGMA), cinv);
    perm5_t t1 = perm5_mul(perm5_mul(c, A5_TAU), cinv);
    a5_and_monomial(bits, lo, mid, G, s1, calls);
    a5_and_monomial(bits, mid, hi, G, t1, calls);
    a5_and_monomial(bits, lo, mid, G, perm5_inv(s1), calls);
    a5_and_monomial(bits, mid, hi, G, perm5_inv(t1), calls);
}

/* 8b. SL_2(F_5)^m matrix-commutator batching */
typedef struct { uint8_t a, b, c, d; } sl2_t;

static sl2_t sl2_mul(sl2_t x, sl2_t y) {
    sl2_t r;
    r.a = (uint8_t)((x.a * y.a + x.b * y.c) % 5);
    r.b = (uint8_t)((x.a * y.b + x.b * y.d) % 5);
    r.c = (uint8_t)((x.c * y.a + x.d * y.c) % 5);
    r.d = (uint8_t)((x.c * y.b + x.d * y.d) % 5);
    return r;
}

static sl2_t sl2_inv(sl2_t x) {
    /* det = 1, so inv([[a,b],[c,d]]) = [[d, -b], [-c, a]] mod 5 */
    sl2_t r;
    r.a = x.d;
    r.b = (uint8_t)((5 - x.b) % 5);
    r.c = (uint8_t)((5 - x.c) % 5);
    r.d = x.a;
    return r;
}

/* Precompute SL_2(F_5) conjugator for order-5 unipotent matrices */
static int sl2_eq(sl2_t x, sl2_t y) {
    return x.a == y.a && x.b == y.b && x.c == y.c && x.d == y.d;
}

static sl2_t sl2_find_conj(sl2_t base, sl2_t target) {
    /* Brute-force over all 120 elements of SL_2(F_5) */
    for (uint8_t a = 0; a < 5; ++a)
    for (uint8_t b = 0; b < 5; ++b)
    for (uint8_t c = 0; c < 5; ++c)
    for (uint8_t d = 0; d < 5; ++d) {
        if ((a * d + 5 - (b * c) % 5) % 5 != 1) continue;
        sl2_t g = {a, b, c, d};
        sl2_t res = sl2_mul(sl2_mul(g, base), sl2_inv(g));
        if (sl2_eq(res, target)) return g;
    }
    sl2_t id = {1, 0, 0, 1};
    return id;
}

/* Find a pair (S, T) in SL_2(F_5) whose commutator is conjugate to S (order 5) */
static sl2_t SL2_S, SL2_T, SL2_COMM;

static void sl2_init_commutator(void) {
    /* Exact self-commuting conjugacy class in SL_2(F_5) (trace 3, order 10, class size 12):
     * S = [[0,1],[4,3]], T = [[4,0],[4,4]] ~ S, [S,T] = [[0,4],[1,3]] ~ S! */
    SL2_S = (sl2_t){0, 1, 4, 3};
    SL2_T = (sl2_t){4, 0, 4, 4};
    SL2_COMM = sl2_mul(sl2_mul(SL2_S, SL2_T), sl2_mul(sl2_inv(SL2_S), sl2_inv(SL2_T)));
}

typedef struct {
    const tree_inst_t *T;
    uint64_t total_calls;
} sl2_ctx_t;

static void sl2_and_eval_rec(sl2_ctx_t *C, int u, sl2_t *G, sl2_t target) {
    C->total_calls++;
    int m = C->T->m;
    if (u >= (1 << C->T->d)) {
        uint32_t v = C->T->leaf_val[u];
        for (int j = 0; j < m; ++j) {
            if ((v >> j) & 1u) G[j] = sl2_mul(G[j], target);
        }
        return;
    }
    sl2_t g = sl2_find_conj(SL2_COMM, target);
    sl2_t ginv = sl2_inv(g);
    sl2_t s1 = sl2_mul(sl2_mul(g, SL2_S), ginv);
    sl2_t t1 = sl2_mul(sl2_mul(g, SL2_T), ginv);
    sl2_and_eval_rec(C, 2 * u,     G, s1);
    sl2_and_eval_rec(C, 2 * u + 1, G, t1);
    sl2_and_eval_rec(C, 2 * u,     G, sl2_inv(s1));
    sl2_and_eval_rec(C, 2 * u + 1, G, sl2_inv(t1));
}

/* 8c. Heisenberg H_3(F_2)^m (nilpotency class 2) */
typedef struct { uint8_t a, b, c; } h3_t;

static h3_t h3_mul(h3_t x, h3_t y) {
    h3_t r;
    r.a = (uint8_t)(x.a ^ y.a);
    r.b = (uint8_t)(x.b ^ y.b);
    r.c = (uint8_t)(x.c ^ y.c ^ (x.a & y.b));
    return r;
}

static h3_t h3_inv(h3_t x) {
    h3_t r;
    r.a = x.a;
    r.b = x.b;
    r.c = (uint8_t)(x.c ^ (x.a & x.b));
    return r;
}

/* ========================================================================= */
/* 9. Verification Drivers & Benchmark Suite                                 */
/* ========================================================================= */

static void run_cm_suite(void) {
    printf("=== [1] COOK-MERTZ 3-REGISTER UNIVARIATE F_q (BIT-LEVEL & PACKED) ===\n");
    printf("%-10s %-3s %-3s %-3s %-5s %-5s %-8s %-10s %-10s %-6s %-6s %-8s\n",
           "Gate", "d", "m", "k", "p", "N_pts", "B_total", "Calls", "S_bits", "AnsOK", "SHA_OK", "NegCtrl");

    /* Part A: Arbitrary lookup gates (m=2,3,4; d=2,3) */
    int configs_lookup[][4] = {
        {2, 2, 2, 0}, /* d=2, m=2, k=2 (b=1) */
        {3, 2, 2, 0}, /* d=3, m=2, k=2 */
        {2, 3, 3, 0}, /* d=2, m=3, k=3 */
        {3, 3, 3, 0}, /* d=3, m=3, k=3 */
        {2, 4, 4, 0}, /* d=2, m=4, k=4 (b=1, D=8, N=9) */
        {3, 4, 4, 0}, /* d=3, m=4, k=4 */
        {2, 4, 2, 0}, /* d=2, m=4, k=2 (b=2, D=12, N=13) - PACKED! */
        {3, 4, 2, 0}  /* d=3, m=4, k=2 - PACKED! */
    };
    int n_lk = (int)(sizeof(configs_lookup) / sizeof(configs_lookup[0]));
    for (int idx = 0; idx < n_lk; ++idx) {
        int d = configs_lookup[idx][0];
        int m = configs_lookup[idx][1];
        int k = configs_lookup[idx][2];
        int b = m / k;
        int D = 2 * k * ((1 << b) - 1);
        int p = next_prime(D + 2);

        tree_inst_t T;
        init_tree(&T, d, m, GATE_LOOKUP, 0x1000u + (uint64_t)idx);
        uint32_t truth = eval_tree_truth(&T, 1);

        cm_ctx_t C;
        cm_init_ctx(&C, &T, k, p, 0);

        int A[MAX_M], B[MAX_M], Creg[MAX_M];
        int A0[MAX_M], B0[MAX_M], C0[MAX_M];
        for (int j = 0; j < k; ++j) {
            A0[j] = A[j] = (int)(xorshift64() % (uint64_t)p);
            B0[j] = B[j] = (int)(xorshift64() % (uint64_t)p);
            C0[j] = Creg[j] = (int)(xorshift64() % (uint64_t)p);
        }
        int tape_init[2 * MAX_M], tape_fin[2 * MAX_M];
        memcpy(tape_init, B0, (size_t)k * sizeof(int));
        memcpy(tape_init + k, C0, (size_t)k * sizeof(int));
        char h_init[65], h_fin[65];
        sha256_hex(tape_init, (size_t)(2 * k) * sizeof(int), h_init);

        cm_eval_rec(&C, 1, A, B, Creg);

        memcpy(tape_fin, B, (size_t)k * sizeof(int));
        memcpy(tape_fin + k, Creg, (size_t)k * sizeof(int));
        sha256_hex(tape_fin, (size_t)(2 * k) * sizeof(int), h_fin);

        /* Decode output A - A0 */
        uint32_t got = 0;
        int ans_ok = 1;
        for (int j = 0; j < k; ++j) {
            int diff = fp_sub(A[j], A0[j], p);
            if (diff >= (1 << b)) ans_ok = 0;
            got |= ((uint32_t)diff << (j * b));
        }
        if (got != truth) ans_ok = 0;
        int sha_ok = (strcmp(h_init, h_fin) == 0);

        /* Negative control 1: drop 1 interpolation point (N - 1 = D) */
        cm_ctx_t C_neg;
        cm_init_ctx(&C_neg, &T, k, p, C.N - 1);
        int An[MAX_M], Bn[MAX_M], Cn[MAX_M];
        memcpy(An, A0, (size_t)k * sizeof(int));
        memcpy(Bn, B0, (size_t)k * sizeof(int));
        memcpy(Cn, C0, (size_t)k * sizeof(int));
        cm_eval_rec(&C_neg, 1, An, Bn, Cn);
        int neg_caught = 0;
        for (int j = 0; j < k; ++j) {
            int diff = fp_sub(An[j], A0[j], p);
            int exp_sub = (int)((truth >> (j * b)) & (uint32_t)((1 << b) - 1));
            if (diff != exp_sub) neg_caught = 1;
        }
        /* Negative control 2: corrupt 1 bit of dirty tape -> SHA mismatch */
        tape_fin[0] ^= 1;
        char h_corrupt[65];
        sha256_hex(tape_fin, (size_t)(2 * k) * sizeof(int), h_corrupt);
        int corrupt_caught = (strcmp(h_init, h_corrupt) != 0);

        int s_bits = 3 * k * ceil_log2(p) + d * (ceil_log2(C.N + 1) + 2);
        printf("%-10s %-3d %-3d %-3d %-5d %-5d %-8d %-10llu %-10d %-6s %-6s %-8s\n",
               (b == 1) ? "LOOKUP" : "LOOKUP_PK", d, m, k, p, C.N, 2 * (C.N + 1),
               (unsigned long long)C.total_calls, s_bits,
               ans_ok ? "PASS" : "FAIL",
               sha_ok ? "PASS" : "FAIL",
               (neg_caught && corrupt_caught) ? "KILLED" : "MISSED");
    }

    /* Part B: Full degree-2m gates for larger m = 8, 16, 32 (d = 2) */
    int configs_large[][3] = {
        {2, 8, 8},
        {3, 8, 8},
        {2, 16, 16},
        {2, 32, 32}
    };
    int n_lg = (int)(sizeof(configs_large) / sizeof(configs_large[0]));
    for (int idx = 0; idx < n_lg; ++idx) {
        int d = configs_large[idx][0];
        int m = configs_large[idx][1];
        int k = configs_large[idx][2];
        int D = 2 * m;
        int p = next_prime(D + 2);

        tree_inst_t T;
        init_tree(&T, d, m, GATE_FULL_DEG2M, 0x2000u + (uint64_t)idx);
        uint32_t truth = eval_tree_truth(&T, 1);

        cm_ctx_t C;
        cm_init_ctx(&C, &T, k, p, 0);

        int A[MAX_M], B[MAX_M], Creg[MAX_M];
        int A0[MAX_M], B0[MAX_M], C0[MAX_M];
        for (int j = 0; j < k; ++j) {
            A0[j] = A[j] = (int)(xorshift64() % (uint64_t)p);
            B0[j] = B[j] = (int)(xorshift64() % (uint64_t)p);
            C0[j] = Creg[j] = (int)(xorshift64() % (uint64_t)p);
        }
        int tape_init[2 * MAX_M], tape_fin[2 * MAX_M];
        memcpy(tape_init, B0, (size_t)k * sizeof(int));
        memcpy(tape_init + k, C0, (size_t)k * sizeof(int));
        char h_init[65], h_fin[65];
        sha256_hex(tape_init, (size_t)(2 * k) * sizeof(int), h_init);

        cm_eval_rec(&C, 1, A, B, Creg);

        memcpy(tape_fin, B, (size_t)k * sizeof(int));
        memcpy(tape_fin + k, Creg, (size_t)k * sizeof(int));
        sha256_hex(tape_fin, (size_t)(2 * k) * sizeof(int), h_fin);

        uint32_t got = 0;
        int ans_ok = 1;
        for (int j = 0; j < k; ++j) {
            int diff = fp_sub(A[j], A0[j], p);
            if (diff > 1) ans_ok = 0;
            got |= ((uint32_t)diff << j);
        }
        if (got != truth) ans_ok = 0;
        int sha_ok = (strcmp(h_init, h_fin) == 0);

        /* Negative control: drop 1 point (N-1 = 2m) */
        cm_ctx_t C_neg;
        cm_init_ctx(&C_neg, &T, k, p, C.N - 1);
        int An[MAX_M], Bn[MAX_M], Cn[MAX_M];
        memcpy(An, A0, (size_t)k * sizeof(int));
        memcpy(Bn, B0, (size_t)k * sizeof(int));
        memcpy(Cn, C0, (size_t)k * sizeof(int));
        cm_eval_rec(&C_neg, 1, An, Bn, Cn);
        int neg_caught = 0;
        for (int j = 0; j < k; ++j) {
            int diff = fp_sub(An[j], A0[j], p);
            if (diff != (int)((truth >> j) & 1u)) neg_caught = 1;
        }

        int s_bits = 3 * k * ceil_log2(p) + d * (ceil_log2(C.N + 1) + 2);
        printf("%-10s %-3d %-3d %-3d %-5d %-5d %-8d %-10llu %-10d %-6s %-6s %-8s\n",
               "DEG2M", d, m, k, p, C.N, 2 * (C.N + 1),
               (unsigned long long)C.total_calls, s_bits,
               ans_ok ? "PASS" : "FAIL",
               sha_ok ? "PASS" : "FAIL",
               neg_caught ? "KILLED" : "MISSED");
    }

    /* Part C: Componentwise AND_m (degree 2, p=5, N=3, B_total=8) */
    int configs_and[][2] = { {4, 8}, {4, 16}, {4, 32} };
    for (int idx = 0; idx < 3; ++idx) {
        int d = configs_and[idx][0];
        int m = configs_and[idx][1];
        int p = 5;
        tree_inst_t T;
        init_tree(&T, d, m, GATE_AND_M, 0x3000u + (uint64_t)idx);
        uint32_t truth = eval_tree_truth(&T, 1);

        cm_ctx_t C;
        cm_init_ctx(&C, &T, m, p, 0);

        int A[MAX_M], B[MAX_M], Creg[MAX_M], A0[MAX_M], B0[MAX_M], C0[MAX_M];
        for (int j = 0; j < m; ++j) {
            A0[j] = A[j] = (int)(xorshift64() % (uint64_t)p);
            B0[j] = B[j] = (int)(xorshift64() % (uint64_t)p);
            C0[j] = Creg[j] = (int)(xorshift64() % (uint64_t)p);
        }
        int tape_init[2 * MAX_M], tape_fin[2 * MAX_M];
        memcpy(tape_init, B0, (size_t)m * sizeof(int));
        memcpy(tape_init + m, C0, (size_t)m * sizeof(int));
        char h_init[65], h_fin[65];
        sha256_hex(tape_init, (size_t)(2 * m) * sizeof(int), h_init);

        cm_eval_rec(&C, 1, A, B, Creg);

        memcpy(tape_fin, B, (size_t)m * sizeof(int));
        memcpy(tape_fin + m, Creg, (size_t)m * sizeof(int));
        sha256_hex(tape_fin, (size_t)(2 * m) * sizeof(int), h_fin);

        uint32_t got = 0;
        int ans_ok = 1;
        for (int j = 0; j < m; ++j) {
            int diff = fp_sub(A[j], A0[j], p);
            if (diff > 1) ans_ok = 0;
            got |= ((uint32_t)diff << j);
        }
        if (got != truth) ans_ok = 0;
        int sha_ok = (strcmp(h_init, h_fin) == 0);
        int s_bits = 3 * m * ceil_log2(p) + d * (ceil_log2(C.N + 1) + 2);
        printf("%-10s %-3d %-3d %-3d %-5d %-5d %-8d %-10llu %-10d %-6s %-6s %-8s\n",
               "AND_M", d, m, m, p, C.N, 2 * (C.N + 1),
               (unsigned long long)C.total_calls, s_bits,
               ans_ok ? "PASS" : "FAIL",
               sha_ok ? "PASS" : "FAIL",
               "N/A");
    }
    printf("\n");
}

static void run_mv_suite(void) {
    printf("=== [2] MULTIVARIATE REED-MULLER / TORUS INTERPOLATION OVER SMALL F_q^r ===\n");
    printf("%-10s %-3s %-3s %-3s %-3s %-8s %-10s %-6s %-6s %-8s\n",
           "Gate", "d", "m", "p", "r", "TorusPts", "Calls", "AnsOK", "SHA_OK", "Drop1Neg");

    /* Test small fields where univariate F_p is IMPOSSIBLE (p < 2m+2):
     * (d=2, m=2, D=4): p=3 needs r=4 -> 2^4 = 16 pts; p=5 needs r=2 -> 4^2 = 16 (or 3^2=9)
     * (d=2, m=3, D=6): p=3 needs r=6 -> 2^6 = 64 pts; p=5 needs r=2 -> 4^2 = 16 pts (d_j=3 <= p-2!)
     */
    int cfgs[][4] = {
        {2, 2, 3, 4}, /* F_3^4, 2^4 = 16 pts (vs F_7 univariate 5 pts) */
        {2, 2, 5, 2}, /* F_5^2, 4^2 = 16 pts */
        {2, 3, 3, 6}, /* F_3^6, 2^6 = 64 pts (vs F_11 univariate 7 pts) */
        {2, 3, 5, 2}  /* F_5^2, 4^2 = 16 pts (d_j=3 = p-2 -> exact full torus!) */
    };
    for (int idx = 0; idx < 4; ++idx) {
        int d = cfgs[idx][0], m = cfgs[idx][1], p = cfgs[idx][2], r = cfgs[idx][3];
        tree_inst_t T;
        init_tree(&T, d, m, GATE_LOOKUP, 0x4000u + (uint64_t)idx);
        uint32_t truth = eval_tree_truth(&T, 1);

        mv_ctx_t M;
        mv_init_ctx(&M, &T, p, r, 0);

        int A[MAX_M], B[MAX_M], Creg[MAX_M], A0[MAX_M], B0[MAX_M], C0[MAX_M];
        for (int j = 0; j < m; ++j) {
            A0[j] = A[j] = (int)(xorshift64() % (uint64_t)p);
            B0[j] = B[j] = (int)(xorshift64() % (uint64_t)p);
            C0[j] = Creg[j] = (int)(xorshift64() % (uint64_t)p);
        }
        int tape_init[2 * MAX_M], tape_fin[2 * MAX_M];
        memcpy(tape_init, B0, (size_t)m * sizeof(int));
        memcpy(tape_init + m, C0, (size_t)m * sizeof(int));
        char h_init[65], h_fin[65];
        sha256_hex(tape_init, (size_t)(2 * m) * sizeof(int), h_init);

        mv_eval_rec(&M, 1, A, B, Creg);

        memcpy(tape_fin, B, (size_t)m * sizeof(int));
        memcpy(tape_fin + m, Creg, (size_t)m * sizeof(int));
        sha256_hex(tape_fin, (size_t)(2 * m) * sizeof(int), h_fin);

        uint32_t got = 0;
        int ans_ok = 1;
        for (int j = 0; j < m; ++j) {
            int diff = fp_sub(A[j], A0[j], p);
            if (diff > 1) ans_ok = 0;
            got |= ((uint32_t)diff << j);
        }
        if (got != truth) ans_ok = 0;
        int sha_ok = (strcmp(h_init, h_fin) == 0);

        /* Negative control: drop 1 point from torus */
        mv_ctx_t Mneg;
        mv_init_ctx(&Mneg, &T, p, r, 1);
        int An[MAX_M], Bn[MAX_M], Cn[MAX_M];
        memcpy(An, A0, (size_t)m * sizeof(int));
        memcpy(Bn, B0, (size_t)m * sizeof(int));
        memcpy(Cn, C0, (size_t)m * sizeof(int));
        mv_eval_rec(&Mneg, 1, An, Bn, Cn);
        int neg_caught = 0;
        for (int j = 0; j < m; ++j) {
            if (fp_sub(An[j], A0[j], p) != (int)((truth >> j) & 1u)) neg_caught = 1;
        }

        printf("%-10s %-3d %-3d %-3d %-3d %-8d %-10llu %-6s %-6s %-8s\n",
               "LOOKUP", d, m, p, r, M.total_pts,
               (unsigned long long)M.total_calls,
               ans_ok ? "PASS" : "FAIL",
               sha_ok ? "PASS" : "FAIL",
               neg_caught ? "KILLED" : "MISSED");
    }
    printf("\n");
}

static void run_crt_suite(void) {
    printf("=== [3] CRT / COMPOSITE-RING BATCHING OVER Z_6 AND Z_{p1*p2} ===\n");
    printf("%-12s %-8s %-3s %-3s %-8s %-8s %-10s %-6s %-6s\n",
           "Ring", "Gate", "d", "m", "N_pts", "B_total", "Calls", "AnsOK", "SHA_OK");

    /* 3a. Z_6 with S_0 = {0,1,3,4} on AND_m (d=4, m=8, 16, 32) */
    int z6_ms[] = {8, 16, 32};
    for (int idx = 0; idx < 3; ++idx) {
        int d = 4, m = z6_ms[idx], k = m / 2;
        tree_inst_t T;
        init_tree(&T, d, m, GATE_AND_M, 0x5000u + (uint64_t)idx);
        uint32_t truth = eval_tree_truth(&T, 1);

        z6_ctx_t Z = { &T, k, 0 };
        int A[MAX_M], B[MAX_M], Creg[MAX_M], A0[MAX_M], B0[MAX_M], C0[MAX_M];
        for (int j = 0; j < k; ++j) {
            A0[j] = A[j] = (int)(xorshift64() % 6u);
            B0[j] = B[j] = (int)(xorshift64() % 6u);
            C0[j] = Creg[j] = (int)(xorshift64() % 6u);
        }
        int tape_init[2 * MAX_M], tape_fin[2 * MAX_M];
        memcpy(tape_init, B0, (size_t)k * sizeof(int));
        memcpy(tape_init + k, C0, (size_t)k * sizeof(int));
        char h_init[65], h_fin[65];
        sha256_hex(tape_init, (size_t)(2 * k) * sizeof(int), h_init);

        z6_and_eval_rec(&Z, 1, A, B, Creg);

        memcpy(tape_fin, B, (size_t)k * sizeof(int));
        memcpy(tape_fin + k, Creg, (size_t)k * sizeof(int));
        sha256_hex(tape_fin, (size_t)(2 * k) * sizeof(int), h_fin);

        uint32_t got = 0;
        for (int j = 0; j < k; ++j) {
            int diff = (A[j] + 6 - A0[j]) % 6;
            int b0 = diff % 2;
            int b1 = diff % 3;
            got |= ((uint32_t)b0 << (2 * j)) | ((uint32_t)b1 << (2 * j + 1));
        }
        int ans_ok = (got == truth);
        int sha_ok = (strcmp(h_init, h_fin) == 0);
        printf("%-12s %-8s %-3d %-3d %-8d %-8d %-10llu %-6s %-6s\n",
               "Z_6(S0)", "AND_M", d, m, 4, 4,
               (unsigned long long)Z.total_calls,
               ans_ok ? "PASS" : "FAIL",
               sha_ok ? "PASS" : "FAIL");
    }

    /* 3b. Zero-divisor Vandermonde obstruction test on Z_6, Z_15, Z_35 vs valid Z_77 */
    int crt_tests[][4] = {
        {2, 2, 2, 3},   /* Z_6  on m=2 (D=4): FAILS (p_min=2 < 6) */
        {2, 2, 3, 5},   /* Z_15 on m=2 (D=4): FAILS (p_min=3 < 6) */
        {2, 2, 5, 7},   /* Z_35 on m=2 (D=4): FAILS (p_min=5 < 6) */
        {2, 2, 7, 11},  /* Z_77 on m=2 (D=4): PASSES (p_min=7 >= 6), N=5 */
        {3, 2, 7, 11},  /* Z_77 on d=3, m=2: PASSES */
        {2, 3, 11, 13}  /* Z_143 on d=2, m=3 (D=6): PASSES (p_min=11 >= 8), N=7 */
    };
    for (int idx = 0; idx < 6; ++idx) {
        int d = crt_tests[idx][0], m = crt_tests[idx][1];
        int p1 = crt_tests[idx][2], p2 = crt_tests[idx][3];
        tree_inst_t T;
        init_tree(&T, d, m, GATE_LOOKUP, 0x6000u + (uint64_t)idx);
        uint32_t truth = eval_tree_truth(&T, 1);

        crt_ctx_t C;
        int ok = crt_init_ctx(&C, &T, p1, p2);
        char rname[32];
        snprintf(rname, sizeof(rname), "Z_%d(%dx%d)", p1 * p2, p1, p2);
        if (!ok) {
            printf("%-12s %-8s %-3d %-3d %-8s %-8s %-10s %-6s %-6s\n",
                   rname, "LOOKUP", d, m, "OBSTR", "OBSTR", "0", "BLOCK", "ZD_ERR");
            continue;
        }
        int modn = p1 * p2;
        int A[MAX_M], B[MAX_M], Creg[MAX_M], A0[MAX_M], B0[MAX_M], C0[MAX_M];
        for (int j = 0; j < m; ++j) {
            A0[j] = A[j] = (int)(xorshift64() % (uint64_t)modn);
            B0[j] = B[j] = (int)(xorshift64() % (uint64_t)modn);
            C0[j] = Creg[j] = (int)(xorshift64() % (uint64_t)modn);
        }
        int tape_init[2 * MAX_M], tape_fin[2 * MAX_M];
        memcpy(tape_init, B0, (size_t)m * sizeof(int));
        memcpy(tape_init + m, C0, (size_t)m * sizeof(int));
        char h_init[65], h_fin[65];
        sha256_hex(tape_init, (size_t)(2 * m) * sizeof(int), h_init);

        crt_eval_rec(&C, 1, A, B, Creg);

        memcpy(tape_fin, B, (size_t)m * sizeof(int));
        memcpy(tape_fin + m, Creg, (size_t)m * sizeof(int));
        sha256_hex(tape_fin, (size_t)(2 * m) * sizeof(int), h_fin);

        uint32_t got = 0;
        int ans_ok = 1;
        for (int j = 0; j < m; ++j) {
            int diff = fp_sub(A[j], A0[j], modn);
            if (diff > 1) ans_ok = 0;
            got |= ((uint32_t)diff << j);
        }
        if (got != truth) ans_ok = 0;
        int sha_ok = (strcmp(h_init, h_fin) == 0);
        printf("%-12s %-8s %-3d %-3d %-8d %-8d %-10llu %-6s %-6s\n",
               rname, "LOOKUP", d, m, C.N, 2 * (C.N + 1),
               (unsigned long long)C.total_calls,
               ans_ok ? "PASS" : "FAIL",
               sha_ok ? "PASS" : "FAIL");
    }
    printf("\n");
}

static void run_group_suite(void) {
    printf("=== [4] NON-COMMUTATIVE GROUP BATCHING: A_5^m, SL_2(F_5)^m, H_3(F_2)^m ===\n");
    printf("%-12s %-10s %-3s %-3s %-8s %-10s %-10s %-6s %-6s\n",
           "Group", "Gate", "d", "m", "B_total", "Calls", "S_data_b", "AnsOK", "SHA_OK");

    /* 4a. A_5^m on AND_m (d=4, m=8, 16, 32) */
    int ms[] = {8, 16, 32};
    for (int idx = 0; idx < 3; ++idx) {
        int d = 4, m = ms[idx];
        tree_inst_t T;
        init_tree(&T, d, m, GATE_AND_M, 0x7000u + (uint64_t)idx);
        uint32_t truth = eval_tree_truth(&T, 1);

        perm5_t G[MAX_M], G0[MAX_M];
        for (int j = 0; j < m; ++j) {
            /* Random dirty state in A_5 (apply random products of sigma, tau) */
            perm5_t st = {{0, 1, 2, 3, 4}};
            for (int step = 0; step < 8; ++step) {
                st = perm5_mul(st, (xorshift64() & 1u) ? A5_SIGMA : A5_TAU);
            }
            G0[j] = G[j] = st;
        }
        char h_init[65], h_fin[65];
        sha256_hex(G0, (size_t)m * sizeof(perm5_t), h_init);

        a5_ctx_t A = { &T, 0 };
        a5_and_eval_rec(&A, 1, G, A5_SIGMA);

        /* Verify output G[j] == G0[j] * sigma^{truth_j}, then uncompute to verify SHA-256! */
        uint32_t got = 0;
        int ans_ok = 1;
        for (int j = 0; j < m; ++j) {
            perm5_t diff = perm5_mul(perm5_inv(G0[j]), G[j]);
            perm5_t id = {{0, 1, 2, 3, 4}};
            if (memcmp(&diff, &A5_SIGMA, sizeof(perm5_t)) == 0) {
                got |= (1u << j);
            } else if (memcmp(&diff, &id, sizeof(perm5_t)) != 0) {
                ans_ok = 0;
            }
        }
        if (got != truth) ans_ok = 0;
        /* Uncompute by multiplying by sigma^{-1} on truth bits -> must match G0 SHA-256 */
        a5_ctx_t Aun = { &T, 0 };
        a5_and_eval_rec(&Aun, 1, G, perm5_inv(A5_SIGMA));
        sha256_hex(G, (size_t)m * sizeof(perm5_t), h_fin);
        int sha_ok = (strcmp(h_init, h_fin) == 0);

        printf("%-12s %-10s %-3d %-3d %-8d %-10llu %-10d %-6s %-6s\n",
               "A_5^m", "AND_M", d, m, 4, (unsigned long long)A.total_calls,
               6 * m, ans_ok ? "PASS" : "FAIL", sha_ok ? "PASS" : "FAIL");
    }

    /* 4b. SL_2(F_5)^m on AND_m (d=4, m=8, 16) */
    sl2_init_commutator();
    for (int idx = 0; idx < 2; ++idx) {
        int d = 4, m = ms[idx];
        tree_inst_t T;
        init_tree(&T, d, m, GATE_AND_M, 0x8000u + (uint64_t)idx);
        uint32_t truth = eval_tree_truth(&T, 1);

        sl2_t G[MAX_M], G0[MAX_M];
        for (int j = 0; j < m; ++j) {
            sl2_t st = {1, 0, 0, 1};
            for (int step = 0; step < 8; ++step) {
                st = sl2_mul(st, (xorshift64() & 1u) ? SL2_S : SL2_T);
            }
            G0[j] = G[j] = st;
        }
        char h_init[65], h_fin[65];
        sha256_hex(G0, (size_t)m * sizeof(sl2_t), h_init);

        sl2_ctx_t C = { &T, 0 };
        sl2_and_eval_rec(&C, 1, G, SL2_S);

        uint32_t got = 0;
        int ans_ok = 1;
        sl2_t id = {1, 0, 0, 1};
        for (int j = 0; j < m; ++j) {
            sl2_t diff = sl2_mul(sl2_inv(G0[j]), G[j]);
            if (sl2_eq(diff, SL2_S)) got |= (1u << j);
            else if (!sl2_eq(diff, id)) ans_ok = 0;
        }
        if (got != truth) ans_ok = 0;
        sl2_ctx_t Cun = { &T, 0 };
        sl2_and_eval_rec(&Cun, 1, G, sl2_inv(SL2_S));
        sha256_hex(G, (size_t)m * sizeof(sl2_t), h_fin);
        int sha_ok = (strcmp(h_init, h_fin) == 0);

        printf("%-12s %-10s %-3d %-3d %-8d %-10llu %-10d %-6s %-6s\n",
               "SL_2(F_5)^m", "AND_M", d, m, 4, (unsigned long long)C.total_calls,
               7 * m, ans_ok ? "PASS" : "FAIL", sha_ok ? "PASS" : "FAIL");
    }

    /* 4c. A_5 nested commutator blowup on a SINGLE degree-2m monomial (2m-way AND) */
    printf("\n--- A_5 Nested Commutator Cost for a SINGLE Degree-2m Monomial (2m-way AND) ---\n");
    printf("%-6s %-6s %-12s %-12s %-8s\n", "m", "deg2m", "A5_Calls", "CM_N_pts", "AnsOK");
    int mono_ms[] = {2, 4, 8, 16, 32};
    for (int idx = 0; idx < 5; ++idx) {
        int m = mono_ms[idx];
        uint8_t bits_all1[64], bits_one0[64];
        for (int i = 0; i < 2 * m; ++i) { bits_all1[i] = 1; bits_one0[i] = 1; }
        bits_one0[2 * m - 1] = 0;

        perm5_t g0 = A5_TAU;
        perm5_t g1 = g0, g2 = g0;
        uint64_t calls1 = 0, calls2 = 0;
        a5_and_monomial(bits_all1, 0, 2 * m, &g1, A5_SIGMA, &calls1);
        a5_and_monomial(bits_one0, 0, 2 * m, &g2, A5_SIGMA, &calls2);

        perm5_t exp1 = perm5_mul(g0, A5_SIGMA);
        int ok = (memcmp(&g1, &exp1, sizeof(perm5_t)) == 0) &&
                 (memcmp(&g2, &g0, sizeof(perm5_t)) == 0);
        printf("%-6d %-6d %-12llu %-12d %-8s\n",
               m, 2 * m, (unsigned long long)calls1, 2 * m + 1, ok ? "PASS" : "FAIL");
    }

    /* 4d. Heisenberg H_3(F_2) nilpotency class-2 obstruction */
    printf("\n--- Heisenberg H_3(F_2) Class-2 Nilpotency Check ---\n");
    h3_t hx = {1, 0, 0}, hy = {0, 1, 0}, hz = {1, 1, 0};
    h3_t c2 = h3_mul(h3_mul(hx, hy), h3_mul(h3_inv(hx), h3_inv(hy)));
    h3_t c3 = h3_mul(h3_mul(c2, hz), h3_mul(h3_inv(c2), h3_inv(hz)));
    printf("H_3(F_2) 2-way commutator [X,Y]   = (%u,%u,%u) -> non-trivial (computes AND_2, B=4, 3m bits)\n",
           c2.a, c2.b, c2.c);
    printf("H_3(F_2) 3-way commutator [[X,Y],Z] = (%u,%u,%u) -> IDENTITY (OBSTRUCTED for deg >= 3!)\n",
           c3.a, c3.b, c3.c);
}

int main(void) {
    run_cm_suite();
    run_mv_suite();
    run_crt_suite();
    run_group_suite();
    return 0;
}
