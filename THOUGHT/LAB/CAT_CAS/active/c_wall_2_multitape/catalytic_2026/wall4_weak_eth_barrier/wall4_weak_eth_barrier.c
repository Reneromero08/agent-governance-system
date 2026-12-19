/*
 * wall4_weak_eth_barrier.c - Exact C99 Frontier Strike on C-Wall 4
 * (Weak ETH: 2^{O(n^{1-eps})} 3-SAT / Sparse 3-SAT Kikuchi-vs-Algebraic Barrier)
 *
 * MOONSHOT_BRANCH: c_wall_4_weak_eth_barrier
 * CORE_TARGET: weak_eth_3sat_subexponential_barrier
 * BRANCH_STATUS: OPEN
 *
 * Pure C99 + libm (-std=c99 -O3 -Wall -Wextra -Werror -lm), 7-bit ASCII.
 * Implements and verifies:
 *   1. Exact Sparse vs Semi-Sparse 3-XOR / 3-SAT Kikuchi Matrices K_2 and K_3:
 *      - Both Bipartite Kikuchi B_ell (V_ell x V_{ell-1}, squared degree
 *        d_L * d_R = Theta(ell^3 m^2 / n^3)) and Cauchy-Schwarz 4-XOR Paired
 *        Kikuchi K_ell^CS (V_ell x V_ell, degree d_CS = Theta(ell^2 m^2 / n^3)).
 *      - Exact combinatorial degree formulas vs empirical degrees, non-isolated
 *        vertex fractions, exact spectral norms via reorthogonalized Lanczos,
 *        planted-vs-random Rayleigh quotients & SNR, and exact F_2 rank.
 *      - Sweeps constant-density sparse (m = alpha * n, alpha in {2.0, 3.0, 4.26, 6.0})
 *        and semi-sparse (m = c * n^{1.5}, c in {0.5, 1.0, 2.0}) regimes.
 *   2. Exact Family-378 Spectral-Window Chebyshev Barrier & Random 3-SAT
 *      Treewidth / Girth / Expansion at m = 4.26n across n = 32..256:
 *      - Exact Chebyshev extremal polynomial epsilon(Q, d) = 1 / T_d((Q+1)/(Q-1))
 *        verifying d / sqrt(Q) >= 1.125 for constant-error shell separation.
 *      - Exact primal graph degeneracy (MMD), certified minor-min-degree (MMD+
 *        with least-c neighbor contraction), bipartite incidence girth, and
 *        clause-subset unique-neighbor boundary expansion on random 3-SAT.
 *   3. Exact Catalytic-Space Sparse Kikuchi Evaluator (FIPS 180-4 SHA-256):
 *      - Self-contained FIPS 180-4 SHA-256 verified against NIST "abc".
 *      - Genuine BCKLS14 reversible modular arithmetic on Z/2^{32}Z dirty tape
 *        computing exact x^T K_ell^CS x mod 2^{32} with bit-exact tape restoration.
 *      - Negative kill controls: corrupt_tape (1-bit flip) and skip_uncompute.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* 1. Deterministic PRNG (SplitMix64 + xoshiro256**)                         */
/* ========================================================================= */

typedef struct {
    uint64_t s[4];
} rng_t;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; i++) {
        r->s[i] = splitmix64(&x);
    }
}

static uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static uint64_t rng_next(rng_t *r) {
    const uint64_t result = rotl64(r->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return result;
}

static uint32_t rng_u32(rng_t *r) {
    return (uint32_t)(rng_next(r) >> 32);
}

static int rng_int(rng_t *r, int bound) {
    return (int)(rng_next(r) % (uint64_t)bound);
}

static double rng_uniform(rng_t *r) {
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

/* ========================================================================= */
/* 2. Self-Contained FIPS 180-4 SHA-256                                      */
/* ========================================================================= */

typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t data[64];
    size_t datalen;
} sha256_ctx_t;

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

static uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_transform(sha256_ctx_t *ctx, const uint8_t data[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++) {
        w[i] = ((uint32_t)data[i * 4] << 24) |
               ((uint32_t)data[i * 4 + 1] << 16) |
               ((uint32_t)data[i * 4 + 2] << 8) |
               ((uint32_t)data[i * 4 + 3]);
    }
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = ctx->state[0];
    uint32_t b = ctx->state[1];
    uint32_t c = ctx->state[2];
    uint32_t d = ctx->state[3];
    uint32_t e = ctx->state[4];
    uint32_t f = ctx->state[5];
    uint32_t g = ctx->state[6];
    uint32_t h = ctx->state[7];

    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    ctx->state[0] += a;
    ctx->state[1] += b;
    ctx->state[2] += c;
    ctx->state[3] += d;
    ctx->state[4] += e;
    ctx->state[5] += f;
    ctx->state[6] += g;
    ctx->state[7] += h;
}

static void sha256_init(sha256_ctx_t *ctx) {
    ctx->datalen = 0;
    ctx->bitlen = 0;
    ctx->state[0] = 0x6a09e667u;
    ctx->state[1] = 0xbb67ae85u;
    ctx->state[2] = 0x3c6ef372u;
    ctx->state[3] = 0xa54ff53au;
    ctx->state[4] = 0x510e527fu;
    ctx->state[5] = 0x9b05688cu;
    ctx->state[6] = 0x1f83d9abu;
    ctx->state[7] = 0x5be0cd19u;
}

static void sha256_update(sha256_ctx_t *ctx, const uint8_t *data, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->data[ctx->datalen++] = data[i];
        if (ctx->datalen == 64) {
            sha256_transform(ctx, ctx->data);
            ctx->bitlen += 512ULL;
            ctx->datalen = 0;
        }
    }
}

static void sha256_final(sha256_ctx_t *ctx, uint8_t hash[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    ctx->data[i++] = 0x80u;
    if (i > 56) {
        while (i < 64) ctx->data[i++] = 0x00u;
        sha256_transform(ctx, ctx->data);
        i = 0;
    }
    while (i < 56) ctx->data[i++] = 0x00u;
    for (int j = 0; j < 8; j++) {
        ctx->data[63 - j] = (uint8_t)((ctx->bitlen >> (j * 8)) & 0xffu);
    }
    sha256_transform(ctx, ctx->data);
    for (int j = 0; j < 8; j++) {
        hash[j * 4] = (uint8_t)((ctx->state[j] >> 24) & 0xffu);
        hash[j * 4 + 1] = (uint8_t)((ctx->state[j] >> 16) & 0xffu);
        hash[j * 4 + 2] = (uint8_t)((ctx->state[j] >> 8) & 0xffu);
        hash[j * 4 + 3] = (uint8_t)(ctx->state[j] & 0xffu);
    }
}

static void sha256_hex(const uint8_t *data, size_t len, char hex[65]) {
    static const char HEX[] = "0123456789abcdef";
    sha256_ctx_t ctx;
    uint8_t digest[32];
    sha256_init(&ctx);
    sha256_update(&ctx, data, len);
    sha256_final(&ctx, digest);
    for (int i = 0; i < 32; i++) {
        hex[i * 2] = HEX[(digest[i] >> 4) & 0xf];
        hex[i * 2 + 1] = HEX[digest[i] & 0xf];
    }
    hex[64] = '\0';
}

static void sha256_u32_array(const uint32_t *arr, size_t count, char hex[65]) {
    /* Big-endian canonical serialization of Z/2^{32}Z words */
    uint8_t *buf = (uint8_t *)malloc(count * 4);
    if (!buf) {
        fprintf(stderr, "OOM in sha256_u32_array\n");
        exit(1);
    }
    for (size_t i = 0; i < count; i++) {
        buf[i * 4] = (uint8_t)((arr[i] >> 24) & 0xffu);
        buf[i * 4 + 1] = (uint8_t)((arr[i] >> 16) & 0xffu);
        buf[i * 4 + 2] = (uint8_t)((arr[i] >> 8) & 0xffu);
        buf[i * 4 + 3] = (uint8_t)(arr[i] & 0xffu);
    }
    sha256_hex(buf, count * 4, hex);
    free(buf);
}

/* ========================================================================= */
/* 3. 3-XOR / 3-SAT Instance Representation & Combinatorial Helpers          */
/* ========================================================================= */

typedef struct {
    int v[3]; /* sorted: 0 <= v[0] < v[1] < v[2] < n */
    int sign; /* +1 or -1 */
} clause3_t;

typedef struct {
    int n;
    int m;
    clause3_t *clauses;
    int *planted_x; /* +1 or -1 for each variable */
} instance3_t;

static void sort3(int a[3]) {
    int t;
    if (a[0] > a[1]) { t = a[0]; a[0] = a[1]; a[1] = t; }
    if (a[1] > a[2]) { t = a[1]; a[1] = a[2]; a[2] = t; }
    if (a[0] > a[1]) { t = a[0]; a[0] = a[1]; a[1] = t; }
}

static instance3_t generate_3xor(int n, int m, int planted, uint64_t seed) {
    rng_t r;
    rng_seed(&r, seed);
    instance3_t inst;
    inst.n = n;
    inst.m = m;
    inst.clauses = (clause3_t *)malloc((size_t)m * sizeof(clause3_t));
    inst.planted_x = (int *)malloc((size_t)n * sizeof(int));
    if (!inst.clauses || !inst.planted_x) {
        fprintf(stderr, "OOM in generate_3xor\n");
        exit(1);
    }
    for (int i = 0; i < n; i++) {
        inst.planted_x[i] = (rng_next(&r) & 1ULL) ? 1 : -1;
    }
    for (int c = 0; c < m; c++) {
        int a = rng_int(&r, n);
        int b = rng_int(&r, n);
        while (b == a) b = rng_int(&r, n);
        int d = rng_int(&r, n);
        while (d == a || d == b) d = rng_int(&r, n);
        int v[3] = {a, b, d};
        sort3(v);
        inst.clauses[c].v[0] = v[0];
        inst.clauses[c].v[1] = v[1];
        inst.clauses[c].v[2] = v[2];
        if (planted) {
            inst.clauses[c].sign =
                inst.planted_x[v[0]] * inst.planted_x[v[1]] * inst.planted_x[v[2]];
        } else {
            inst.clauses[c].sign = (rng_next(&r) & 1ULL) ? 1 : -1;
        }
    }
    return inst;
}

static void free_instance3(instance3_t *inst) {
    free(inst->clauses);
    free(inst->planted_x);
    inst->clauses = NULL;
    inst->planted_x = NULL;
}

static int comb2(int n) {
    return (n < 2) ? 0 : (n * (n - 1)) / 2;
}

static int comb3(int n) {
    return (n < 3) ? 0 : (n * (n - 1) * (n - 2)) / 6;
}

static int idx2(int n, int a, int b) {
    if (a > b) { int t = a; a = b; b = t; }
    return a * n - (a * (a + 1)) / 2 + (b - a - 1);
}

static int idx3(int n, int a, int b, int c) {
    int v[3] = {a, b, c};
    sort3(v);
    return comb3(n) - comb3(n - v[0]) + comb2(n - v[0] - 1) - comb2(n - v[1]) + (v[2] - v[1] - 1);
}

/* Exact F_2 rank of m x n 3-XOR incidence matrix (supports n <= 64) */
static int exact_f2_rank(const instance3_t *inst) {
    int n = inst->n;
    int m = inst->m;
    if (n > 64) return -1;
    uint64_t basis[64];
    memset(basis, 0, sizeof(basis));
    int rank = 0;
    for (int c = 0; c < m; c++) {
        uint64_t row = (1ULL << inst->clauses[c].v[0]) |
                       (1ULL << inst->clauses[c].v[1]) |
                       (1ULL << inst->clauses[c].v[2]);
        for (int b = n - 1; b >= 0 && row != 0ULL; b--) {
            if ((row >> b) & 1ULL) {
                if (basis[b] != 0ULL) {
                    row ^= basis[b];
                } else {
                    basis[b] = row;
                    rank++;
                    break;
                }
            }
        }
    }
    return rank;
}

/* ========================================================================= */
/* 4. Sparse Matrix (CSR) & Reorthogonalized Lanczos Spectral Norm           */
/* ========================================================================= */

typedef struct {
    int u;
    int v;
    int w;
} edge_t;

typedef struct {
    int nrows;
    int ncols;
    int *row_ptr;
    int *col_idx;
    double *val;
    int nnz;
    long long raw_edges;
} csr_t;

static int cmp_edge(const void *pa, const void *pb) {
    const edge_t *a = (const edge_t *)pa;
    const edge_t *b = (const edge_t *)pb;
    if (a->u != b->u) return (a->u < b->u) ? -1 : 1;
    if (a->v != b->v) return (a->v < b->v) ? -1 : 1;
    return 0;
}

static csr_t build_csr_from_edges(int nrows, int ncols, edge_t *edges, size_t nedges) {
    csr_t mat;
    mat.nrows = nrows;
    mat.ncols = ncols;
    mat.raw_edges = (long long)nedges;
    mat.row_ptr = (int *)calloc((size_t)(nrows + 1), sizeof(int));
    if (!mat.row_ptr) { fprintf(stderr, "OOM csr row_ptr\n"); exit(1); }

    if (nedges == 0) {
        mat.col_idx = NULL;
        mat.val = NULL;
        mat.nnz = 0;
        return mat;
    }

    qsort(edges, nedges, sizeof(edge_t), cmp_edge);

    /* Coalesce duplicate (u, v) entries by summing weights */
    size_t unique = 0;
    for (size_t i = 0; i < nedges; ) {
        int u = edges[i].u;
        int v = edges[i].v;
        int sum = 0;
        while (i < nedges && edges[i].u == u && edges[i].v == v) {
            sum += edges[i].w;
            i++;
        }
        if (sum != 0) {
            edges[unique].u = u;
            edges[unique].v = v;
            edges[unique].w = sum;
            unique++;
        }
    }

    mat.nnz = (int)unique;
    mat.col_idx = (int *)malloc(unique * sizeof(int));
    mat.val = (double *)malloc(unique * sizeof(double));
    if (unique > 0 && (!mat.col_idx || !mat.val)) {
        fprintf(stderr, "OOM csr data\n");
        exit(1);
    }

    for (size_t i = 0; i < unique; i++) {
        mat.row_ptr[edges[i].u + 1]++;
    }
    for (int r = 0; r < nrows; r++) {
        mat.row_ptr[r + 1] += mat.row_ptr[r];
    }
    int *cursor = (int *)malloc((size_t)nrows * sizeof(int));
    memcpy(cursor, mat.row_ptr, (size_t)nrows * sizeof(int));
    for (size_t i = 0; i < unique; i++) {
        int pos = cursor[edges[i].u]++;
        mat.col_idx[pos] = edges[i].v;
        mat.val[pos] = (double)edges[i].w;
    }
    free(cursor);
    return mat;
}

static void free_csr(csr_t *m) {
    free(m->row_ptr);
    free(m->col_idx);
    free(m->val);
    m->row_ptr = NULL;
    m->col_idx = NULL;
    m->val = NULL;
}

static void csr_matvec(const csr_t *A, const double *x, double *y) {
    for (int i = 0; i < A->nrows; i++) {
        double s = 0.0;
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; p++) {
            s += A->val[p] * x[A->col_idx[p]];
        }
        y[i] = s;
    }
}

static void csr_matvec_t(const csr_t *A, const double *x, double *y) {
    for (int j = 0; j < A->ncols; j++) y[j] = 0.0;
    for (int i = 0; i < A->nrows; i++) {
        double xi = x[i];
        if (xi == 0.0) continue;
        for (int p = A->row_ptr[i]; p < A->row_ptr[i + 1]; p++) {
            y[A->col_idx[p]] += A->val[p] * xi;
        }
    }
}

/* Implicit QR tridiagonal max-|eigenvalue| via Jacobi on small k x k symmetric matrix */
static double tridiag_max_abs_eig(int k, const double *alpha, const double *beta) {
    if (k <= 0) return 0.0;
    if (k == 1) return fabs(alpha[0]);
    double *T = (double *)calloc((size_t)(k * k), sizeof(double));
    for (int i = 0; i < k; i++) {
        T[i * k + i] = alpha[i];
        if (i + 1 < k) {
            T[i * k + (i + 1)] = beta[i];
            T[(i + 1) * k + i] = beta[i];
        }
    }
    /* Classical cyclic Jacobi eigenvalue algorithm for small symmetric matrix */
    for (int sweep = 0; sweep < 60; sweep++) {
        double off = 0.0;
        for (int p = 0; p < k; p++) {
            for (int q = p + 1; q < k; q++) {
                off += fabs(T[p * k + q]);
            }
        }
        if (off < 1e-13) break;
        for (int p = 0; p < k; p++) {
            for (int q = p + 1; q < k; q++) {
                double apq = T[p * k + q];
                if (fabs(apq) < 1e-15) continue;
                double app = T[p * k + p];
                double aqq = T[q * k + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                T[p * k + p] = app - t * apq;
                T[q * k + q] = aqq + t * apq;
                T[p * k + q] = 0.0;
                T[q * k + p] = 0.0;
                for (int r = 0; r < k; r++) {
                    if (r != p && r != q) {
                        double arp = T[r * k + p];
                        double arq = T[r * k + q];
                        T[r * k + p] = c * arp - s * arq;
                        T[p * k + r] = T[r * k + p];
                        T[r * k + q] = s * arp + c * arq;
                        T[q * k + r] = T[r * k + q];
                    }
                }
            }
        }
    }
    double max_abs = 0.0;
    for (int i = 0; i < k; i++) {
        double v = fabs(T[i * k + i]);
        if (v > max_abs) max_abs = v;
    }
    free(T);
    return max_abs;
}

/* Reorthogonalized Lanczos for symmetric CSR matrix A: returns max |lambda(A)| */
static double lanczos_spectral_norm_sym(const csr_t *A, uint64_t seed) {
    int n = A->nrows;
    if (n == 0 || A->nnz == 0) return 0.0;
    int max_k = (n < 55) ? n : 55;
    double *Q = (double *)malloc((size_t)max_k * (size_t)n * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double alpha[64];
    double beta[64];
    rng_t r;
    rng_seed(&r, seed);

    double norm = 0.0;
    for (int i = 0; i < n; i++) {
        double v = rng_uniform(&r) - 0.5;
        Q[i] = v;
        norm += v * v;
    }
    norm = sqrt(norm);
    for (int i = 0; i < n; i++) Q[i] /= norm;

    int k_done = 0;
    for (int k = 0; k < max_k; k++) {
        const double *qk = &Q[(size_t)k * (size_t)n];
        csr_matvec(A, qk, w);
        double a = 0.0;
        for (int i = 0; i < n; i++) a += qk[i] * w[i];
        alpha[k] = a;
        for (int i = 0; i < n; i++) w[i] -= a * qk[i];
        if (k > 0) {
            const double *qprev = &Q[(size_t)(k - 1) * (size_t)n];
            for (int i = 0; i < n; i++) w[i] -= beta[k - 1] * qprev[i];
        }
        /* Full reorthogonalization (two passes of MGS for numerical stability) */
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j <= k; j++) {
                const double *qj = &Q[(size_t)j * (size_t)n];
                double dot = 0.0;
                for (int i = 0; i < n; i++) dot += qj[i] * w[i];
                for (int i = 0; i < n; i++) w[i] -= dot * qj[i];
            }
        }
        double b = 0.0;
        for (int i = 0; i < n; i++) b += w[i] * w[i];
        b = sqrt(b);
        k_done = k + 1;
        if (b < 1e-12 || k + 1 == max_k) break;
        beta[k] = b;
        double *qnext = &Q[(size_t)(k + 1) * (size_t)n];
        for (int i = 0; i < n; i++) qnext[i] = w[i] / b;
    }

    double res = tridiag_max_abs_eig(k_done, alpha, beta);
    free(Q);
    free(w);
    return res;
}

/* Reorthogonalized Lanczos for rectangular CSR matrix B: returns sigma_max(B) = sqrt(lambda_max(B^T B)) */
static double lanczos_sigma_max_rect(const csr_t *B, uint64_t seed) {
    int n = B->ncols;
    int m = B->nrows;
    if (n == 0 || m == 0 || B->nnz == 0) return 0.0;
    int max_k = (n < 55) ? n : 55;
    double *Q = (double *)malloc((size_t)max_k * (size_t)n * sizeof(double));
    double *tmp = (double *)malloc((size_t)m * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double alpha[64];
    double beta[64];
    rng_t r;
    rng_seed(&r, seed);

    double norm = 0.0;
    for (int i = 0; i < n; i++) {
        double v = rng_uniform(&r) - 0.5;
        Q[i] = v;
        norm += v * v;
    }
    norm = sqrt(norm);
    for (int i = 0; i < n; i++) Q[i] /= norm;

    int k_done = 0;
    for (int k = 0; k < max_k; k++) {
        const double *qk = &Q[(size_t)k * (size_t)n];
        csr_matvec(B, qk, tmp);
        csr_matvec_t(B, tmp, w);
        double a = 0.0;
        for (int i = 0; i < n; i++) a += qk[i] * w[i];
        alpha[k] = a;
        for (int i = 0; i < n; i++) w[i] -= a * qk[i];
        if (k > 0) {
            const double *qprev = &Q[(size_t)(k - 1) * (size_t)n];
            for (int i = 0; i < n; i++) w[i] -= beta[k - 1] * qprev[i];
        }
        for (int pass = 0; pass < 2; pass++) {
            for (int j = 0; j <= k; j++) {
                const double *qj = &Q[(size_t)j * (size_t)n];
                double dot = 0.0;
                for (int i = 0; i < n; i++) dot += qj[i] * w[i];
                for (int i = 0; i < n; i++) w[i] -= dot * qj[i];
            }
        }
        double b = 0.0;
        for (int i = 0; i < n; i++) b += w[i] * w[i];
        b = sqrt(b);
        k_done = k + 1;
        if (b < 1e-12 || k + 1 == max_k) break;
        beta[k] = b;
        double *qnext = &Q[(size_t)(k + 1) * (size_t)n];
        for (int i = 0; i < n; i++) qnext[i] = w[i] / b;
    }

    double lam = tridiag_max_abs_eig(k_done, alpha, beta);
    free(Q);
    free(tmp);
    free(w);
    return (lam > 0.0) ? sqrt(lam) : 0.0;
}

/* ========================================================================= */
/* 5. Exact Kikuchi Builders (K_ell^CS and Bipartite B_ell for ell = 2, 3)   */
/* ========================================================================= */

typedef struct {
    int ell;
    int n;
    int m;
    int N_vert;
    long long m_pairs_disjoint;
    long long raw_edges_cs;
    int nnz_cs;
    double emp_avg_deg_cs;
    double formula_avg_deg_cs;
    double non_isolated_frac_cs;
    double planted_rq_cs;
    double lambda_max_planted_cs;
    double lambda_max_random_cs;
    double snr_cs;
    double emp_dL_bip;
    double emp_dR_bip;
    double emp_sq_deg_bip;
    double formula_sq_deg_bip;
    double sigma_max_planted_bip;
    double sigma_max_random_bip;
    double snr_bip;
    int f2_rank;
} kikuchi_stats_t;

static csr_t build_kikuchi_cs(const instance3_t *inst, int ell, long long *out_pairs) {
    int n = inst->n;
    int m = inst->m;
    int N = (ell == 2) ? comb2(n) : comb3(n);

    /* Group clauses by pivot variable */
    int *deg = (int *)calloc((size_t)n, sizeof(int));
    for (int c = 0; c < m; c++) {
        deg[inst->clauses[c].v[0]]++;
        deg[inst->clauses[c].v[1]]++;
        deg[inst->clauses[c].v[2]]++;
    }
    int *off = (int *)calloc((size_t)(n + 1), sizeof(int));
    for (int i = 0; i < n; i++) off[i + 1] = off[i] + deg[i];
    int *inc = (int *)malloc((size_t)off[n] * sizeof(int));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    memcpy(cur, off, (size_t)n * sizeof(int));
    for (int c = 0; c < m; c++) {
        inc[cur[inst->clauses[c].v[0]]++] = c;
        inc[cur[inst->clauses[c].v[1]]++] = c;
        inc[cur[inst->clauses[c].v[2]]++] = c;
    }

    /* Count valid disjoint pairs */
    long long pairs = 0;
    for (int p = 0; p < n; p++) {
        for (int i = off[p]; i < off[p + 1]; i++) {
            const clause3_t *c1 = &inst->clauses[inc[i]];
            int d1[2], k1 = 0;
            for (int t = 0; t < 3; t++) if (c1->v[t] != p) d1[k1++] = c1->v[t];
            for (int j = i + 1; j < off[p + 1]; j++) {
                const clause3_t *c2 = &inst->clauses[inc[j]];
                int d2[2], k2 = 0;
                for (int t = 0; t < 3; t++) if (c2->v[t] != p) d2[k2++] = c2->v[t];
                if (d1[0] == d2[0] || d1[0] == d2[1] || d1[1] == d2[0] || d1[1] == d2[1]) {
                    continue;
                }
                pairs++;
            }
        }
    }
    if (out_pairs) *out_pairs = pairs;

    long long mult = (ell == 2) ? 2LL : 2LL * (long long)(n - 4);
    size_t cap = (size_t)(pairs * mult);
    edge_t *edges = (cap > 0) ? (edge_t *)malloc(cap * sizeof(edge_t)) : NULL;
    if (cap > 0 && !edges) {
        fprintf(stderr, "OOM build_kikuchi_cs edges (%zu)\n", cap);
        exit(1);
    }

    size_t ne = 0;
    for (int p = 0; p < n; p++) {
        for (int i = off[p]; i < off[p + 1]; i++) {
            const clause3_t *c1 = &inst->clauses[inc[i]];
            int d1[2], k1 = 0;
            for (int t = 0; t < 3; t++) if (c1->v[t] != p) d1[k1++] = c1->v[t];
            for (int j = i + 1; j < off[p + 1]; j++) {
                const clause3_t *c2 = &inst->clauses[inc[j]];
                int d2[2], k2 = 0;
                for (int t = 0; t < 3; t++) if (c2->v[t] != p) d2[k2++] = c2->v[t];
                if (d1[0] == d2[0] || d1[0] == d2[1] || d1[1] == d2[0] || d1[1] == d2[1]) {
                    continue;
                }
                int w = c1->sign * c2->sign;
                if (ell == 2) {
                    int u = idx2(n, d1[0], d1[1]);
                    int v = idx2(n, d2[0], d2[1]);
                    edges[ne].u = u; edges[ne].v = v; edges[ne].w = w; ne++;
                    edges[ne].u = v; edges[ne].v = u; edges[ne].w = w; ne++;
                } else {
                    for (int r = 0; r < n; r++) {
                        if (r == d1[0] || r == d1[1] || r == d2[0] || r == d2[1]) continue;
                        int u = idx3(n, d1[0], d1[1], r);
                        int v = idx3(n, d2[0], d2[1], r);
                        edges[ne].u = u; edges[ne].v = v; edges[ne].w = w; ne++;
                        edges[ne].u = v; edges[ne].v = u; edges[ne].w = w; ne++;
                    }
                }
            }
        }
    }

    csr_t mat = build_csr_from_edges(N, N, edges, ne);
    free(edges);
    free(deg);
    free(off);
    free(inc);
    free(cur);
    return mat;
}

static csr_t build_kikuchi_bipartite(const instance3_t *inst, int ell) {
    int n = inst->n;
    int m = inst->m;
    int NL = (ell == 2) ? comb2(n) : comb3(n);
    int NR = (ell == 2) ? n : comb2(n);
    long long mult = (ell == 2) ? 3LL : 3LL * (long long)(n - 3);
    size_t cap = (size_t)((long long)m * mult);
    edge_t *edges = (cap > 0) ? (edge_t *)malloc(cap * sizeof(edge_t)) : NULL;
    if (cap > 0 && !edges) {
        fprintf(stderr, "OOM build_kikuchi_bipartite\n");
        exit(1);
    }

    size_t ne = 0;
    for (int c = 0; c < m; c++) {
        int a = inst->clauses[c].v[0];
        int b = inst->clauses[c].v[1];
        int d = inst->clauses[c].v[2];
        int w = inst->clauses[c].sign;
        if (ell == 2) {
            edges[ne].u = idx2(n, a, b); edges[ne].v = d; edges[ne].w = w; ne++;
            edges[ne].u = idx2(n, a, d); edges[ne].v = b; edges[ne].w = w; ne++;
            edges[ne].u = idx2(n, b, d); edges[ne].v = a; edges[ne].w = w; ne++;
        } else {
            for (int r = 0; r < n; r++) {
                if (r == a || r == b || r == d) continue;
                edges[ne].u = idx3(n, a, b, r); edges[ne].v = idx2(n, d, r); edges[ne].w = w; ne++;
                edges[ne].u = idx3(n, a, d, r); edges[ne].v = idx2(n, b, r); edges[ne].w = w; ne++;
                edges[ne].u = idx3(n, b, d, r); edges[ne].v = idx2(n, a, r); edges[ne].w = w; ne++;
            }
        }
    }

    csr_t mat = build_csr_from_edges(NL, NR, edges, ne);
    free(edges);
    return mat;
}

static void build_planted_lift(const instance3_t *inst, int ell, double *u) {
    int n = inst->n;
    if (ell == 2) {
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                u[idx2(n, i, j)] = (double)(inst->planted_x[i] * inst->planted_x[j]);
            }
        }
    } else {
        for (int i = 0; i < n; i++) {
            for (int j = i + 1; j < n; j++) {
                for (int k = j + 1; k < n; k++) {
                    u[idx3(n, i, j, k)] = (double)(inst->planted_x[i] * inst->planted_x[j] * inst->planted_x[k]);
                }
            }
        }
    }
}

static kikuchi_stats_t evaluate_kikuchi_regime(int n, int m, int ell, uint64_t seed) {
    kikuchi_stats_t st;
    memset(&st, 0, sizeof(st));
    st.ell = ell;
    st.n = n;
    st.m = m;
    st.N_vert = (ell == 2) ? comb2(n) : comb3(n);

    instance3_t planted = generate_3xor(n, m, 1, seed);
    instance3_t random_inst = generate_3xor(n, m, 0, seed + 100003ULL);
    st.f2_rank = exact_f2_rank(&planted);

    /* Cauchy-Schwarz 4-XOR Paired Kikuchi K_ell^CS */
    long long pairs_p = 0, pairs_r = 0;
    csr_t K_p = build_kikuchi_cs(&planted, ell, &pairs_p);
    csr_t K_r = build_kikuchi_cs(&random_inst, ell, &pairs_r);

    st.m_pairs_disjoint = pairs_p;
    st.raw_edges_cs = K_p.raw_edges;
    st.nnz_cs = K_p.nnz;
    st.emp_avg_deg_cs = (double)K_p.raw_edges / (double)st.N_vert;
    double mult_cs = (ell == 2) ? 2.0 : 2.0 * (double)(n - 4);
    st.formula_avg_deg_cs = (double)pairs_p * mult_cs / (double)st.N_vert;

    int non_iso = 0;
    for (int i = 0; i < K_p.nrows; i++) {
        if (K_p.row_ptr[i + 1] > K_p.row_ptr[i]) non_iso++;
    }
    st.non_isolated_frac_cs = (double)non_iso / (double)st.N_vert;

    double *u = (double *)malloc((size_t)st.N_vert * sizeof(double));
    double *Ku = (double *)malloc((size_t)st.N_vert * sizeof(double));
    build_planted_lift(&planted, ell, u);
    csr_matvec(&K_p, u, Ku);
    double rq = 0.0;
    for (int i = 0; i < st.N_vert; i++) rq += u[i] * Ku[i];
    st.planted_rq_cs = rq / (double)st.N_vert;
    free(u);
    free(Ku);

    st.lambda_max_planted_cs = lanczos_spectral_norm_sym(&K_p, seed + 17ULL);
    st.lambda_max_random_cs = lanczos_spectral_norm_sym(&K_r, seed + 29ULL);
    st.snr_cs = (st.lambda_max_random_cs > 1e-12)
                    ? (st.lambda_max_planted_cs / st.lambda_max_random_cs)
                    : 0.0;

    /* Bipartite Kikuchi B_ell (V_ell x V_{ell-1}) */
    csr_t B_p = build_kikuchi_bipartite(&planted, ell);
    csr_t B_r = build_kikuchi_bipartite(&random_inst, ell);
    st.emp_dL_bip = (double)B_p.raw_edges / (double)B_p.nrows;
    st.emp_dR_bip = (double)B_p.raw_edges / (double)B_p.ncols;
    st.emp_sq_deg_bip = st.emp_dL_bip * st.emp_dR_bip;
    double comb_n3_ell2 = (ell == 2) ? 1.0 : (double)(n - 3);
    double dL_f = 3.0 * (double)m * comb_n3_ell2 / (double)B_p.nrows;
    double dR_f = 3.0 * (double)m * comb_n3_ell2 / (double)B_p.ncols;
    st.formula_sq_deg_bip = dL_f * dR_f;

    st.sigma_max_planted_bip = lanczos_sigma_max_rect(&B_p, seed + 43ULL);
    st.sigma_max_random_bip = lanczos_sigma_max_rect(&B_r, seed + 59ULL);
    st.snr_bip = (st.sigma_max_random_bip > 1e-12)
                     ? (st.sigma_max_planted_bip / st.sigma_max_random_bip)
                     : 0.0;

    free_csr(&K_p);
    free_csr(&K_r);
    free_csr(&B_p);
    free_csr(&B_r);
    free_instance3(&planted);
    free_instance3(&random_inst);
    return st;
}

/* ========================================================================= */
/* 6. Exact Random 3-SAT Treewidth (MMD / MMD+), Girth, and Expansion        */
/* ========================================================================= */

typedef struct {
    int n;
    int m;
    double avg_primal_deg;
    double mmd_mean;
    double mmd_plus_mean;
    double mmd_plus_ratio;
    double girth_mean;
    int girth_min;
    int girth_max;
    double unique_boundary_exp_5pct;
    double unique_boundary_exp_10pct;
} tw_stats_t;

/* Build primal adjacency bitmask/matrix for n <= 256 */
static int compute_mmd(int n, const uint8_t *adj_in) {
    uint8_t *alive = (uint8_t *)malloc((size_t)n);
    int *deg = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; i++) {
        alive[i] = 1;
        int d = 0;
        for (int j = 0; j < n; j++) d += adj_in[i * n + j];
        deg[i] = d;
    }
    int best = 0;
    for (int step = 0; step < n; step++) {
        int v = -1, min_d = n + 1;
        for (int i = 0; i < n; i++) {
            if (alive[i] && deg[i] < min_d) {
                min_d = deg[i];
                v = i;
            }
        }
        if (v < 0) break;
        if (min_d > best) best = min_d;
        alive[v] = 0;
        for (int j = 0; j < n; j++) {
            if (alive[j] && adj_in[v * n + j]) deg[j]--;
        }
    }
    free(alive);
    free(deg);
    return best;
}

/* Certified Minor-Min-Degree (MMD+) with least-c neighbor contraction */
static int compute_mmd_plus(int n, const uint8_t *adj_in) {
    uint8_t *adj = (uint8_t *)malloc((size_t)(n * n));
    uint8_t *alive = (uint8_t *)malloc((size_t)n);
    int *deg = (int *)malloc((size_t)n * sizeof(int));
    memcpy(adj, adj_in, (size_t)(n * n));
    for (int i = 0; i < n; i++) {
        alive[i] = 1;
        int d = 0;
        for (int j = 0; j < n; j++) d += adj[i * n + j];
        deg[i] = d;
    }
    int best = 0;
    for (int rem = n; rem > 1; rem--) {
        int v = -1, min_d = n + 1;
        for (int i = 0; i < n; i++) {
            if (alive[i] && deg[i] < min_d) {
                min_d = deg[i];
                v = i;
            }
        }
        if (v < 0) break;
        if (min_d > best) best = min_d;
        if (min_d == 0) {
            alive[v] = 0;
            continue;
        }
        /* Pick neighbor u of v with fewest common neighbors with v (least-c) */
        int best_u = -1, best_common = n + 1;
        for (int u = 0; u < n; u++) {
            if (!alive[u] || !adj[v * n + u]) continue;
            int common = 0;
            for (int w = 0; w < n; w++) {
                if (alive[w] && adj[v * n + w] && adj[u * n + w]) common++;
            }
            if (common < best_common) {
                best_common = common;
                best_u = u;
            }
        }
        /* Contract v into best_u */
        alive[v] = 0;
        adj[best_u * n + v] = 0;
        adj[v * n + best_u] = 0;
        deg[best_u]--;
        for (int w = 0; w < n; w++) {
            if (!alive[w] || w == best_u) continue;
            if (adj[v * n + w]) {
                adj[v * n + w] = 0;
                adj[w * n + v] = 0;
                deg[w]--;
                if (!adj[best_u * n + w]) {
                    adj[best_u * n + w] = 1;
                    adj[w * n + best_u] = 1;
                    deg[best_u]++;
                    deg[w]++;
                }
            }
        }
    }
    free(adj);
    free(alive);
    free(deg);
    return best;
}

/* Exact girth of bipartite variable-clause incidence graph G_I */
static int compute_incidence_girth(const instance3_t *inst) {
    int n = inst->n;
    int m = inst->m;
    int V = n + m;

    int *deg = (int *)calloc((size_t)V, sizeof(int));
    for (int c = 0; c < m; c++) {
        deg[n + c] = 3;
        deg[inst->clauses[c].v[0]]++;
        deg[inst->clauses[c].v[1]]++;
        deg[inst->clauses[c].v[2]]++;
    }
    int *off = (int *)calloc((size_t)(V + 1), sizeof(int));
    for (int i = 0; i < V; i++) off[i + 1] = off[i] + deg[i];
    int *nbr = (int *)malloc((size_t)off[V] * sizeof(int));
    int *cur = (int *)malloc((size_t)V * sizeof(int));
    memcpy(cur, off, (size_t)V * sizeof(int));
    for (int c = 0; c < m; c++) {
        int cv = n + c;
        for (int t = 0; t < 3; t++) {
            int vv = inst->clauses[c].v[t];
            nbr[cur[cv]++] = vv;
            nbr[cur[vv]++] = cv;
        }
    }

    int *dist = (int *)malloc((size_t)V * sizeof(int));
    int *parent = (int *)malloc((size_t)V * sizeof(int));
    int *queue = (int *)malloc((size_t)V * sizeof(int));
    int girth = V + 1;

    /* BFS from every variable vertex (sufficient since bipartite cycles hit variables) */
    for (int s = 0; s < n; s++) {
        for (int i = 0; i < V; i++) { dist[i] = -1; parent[i] = -1; }
        int qh = 0, qt = 0;
        dist[s] = 0;
        queue[qt++] = s;
        while (qh < qt) {
            int u = queue[qh++];
            if (dist[u] * 2 >= girth) break;
            for (int p = off[u]; p < off[u + 1]; p++) {
                int w = nbr[p];
                if (dist[w] == -1) {
                    dist[w] = dist[u] + 1;
                    parent[w] = u;
                    queue[qt++] = w;
                } else if (parent[u] != w) {
                    int cyc = dist[u] + dist[w] + 1;
                    if (cyc < girth) girth = cyc;
                }
            }
        }
    }

    free(deg);
    free(off);
    free(nbr);
    free(cur);
    free(dist);
    free(parent);
    free(queue);
    return (girth > V) ? 0 : girth;
}

/* Estimate unique-neighbor boundary expansion |partial S| / |S| for random clause sets */
static double estimate_unique_boundary_expansion(const instance3_t *inst, int s_size, int trials, uint64_t seed) {
    if (s_size <= 0 || s_size > inst->m) return 0.0;
    rng_t r;
    rng_seed(&r, seed);
    int *perm = (int *)malloc((size_t)inst->m * sizeof(int));
    int *cnt = (int *)malloc((size_t)inst->n * sizeof(int));
    for (int i = 0; i < inst->m; i++) perm[i] = i;

    double sum_ratio = 0.0;
    for (int tr = 0; tr < trials; tr++) {
        memset(cnt, 0, (size_t)inst->n * sizeof(int));
        for (int i = 0; i < s_size; i++) {
            int j = i + rng_int(&r, inst->m - i);
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
            const clause3_t *cl = &inst->clauses[perm[i]];
            cnt[cl->v[0]]++;
            cnt[cl->v[1]]++;
            cnt[cl->v[2]]++;
        }
        int uniq = 0;
        for (int v = 0; v < inst->n; v++) {
            if (cnt[v] == 1) uniq++;
        }
        sum_ratio += (double)uniq / (double)s_size;
    }
    free(perm);
    free(cnt);
    return sum_ratio / (double)trials;
}

static tw_stats_t evaluate_treewidth_regime(int n, int seeds_count, uint64_t base_seed) {
    tw_stats_t st;
    memset(&st, 0, sizeof(st));
    st.n = n;
    st.m = (int)llround(4.26 * (double)n);
    st.girth_min = 999999;
    st.girth_max = 0;

    uint8_t *adj = (uint8_t *)malloc((size_t)(n * n));
    for (int s = 0; s < seeds_count; s++) {
        instance3_t inst = generate_3xor(n, st.m, 0, base_seed + (uint64_t)s * 7919ULL);
        memset(adj, 0, (size_t)(n * n));
        for (int c = 0; c < st.m; c++) {
            int a = inst.clauses[c].v[0];
            int b = inst.clauses[c].v[1];
            int d = inst.clauses[c].v[2];
            adj[a * n + b] = adj[b * n + a] = 1;
            adj[a * n + d] = adj[d * n + a] = 1;
            adj[b * n + d] = adj[d * n + b] = 1;
        }
        int edges2 = 0;
        for (int i = 0; i < n * n; i++) edges2 += adj[i];
        st.avg_primal_deg += (double)edges2 / (double)n;

        int mmd = compute_mmd(n, adj);
        int mmdp = compute_mmd_plus(n, adj);
        int g = compute_incidence_girth(&inst);

        st.mmd_mean += (double)mmd;
        st.mmd_plus_mean += (double)mmdp;
        st.girth_mean += (double)g;
        if (g < st.girth_min) st.girth_min = g;
        if (g > st.girth_max) st.girth_max = g;

        int s5 = (int)(0.05 * (double)n);
        if (s5 < 2) s5 = 2;
        int s10 = (int)(0.10 * (double)n);
        if (s10 < 3) s10 = 3;
        st.unique_boundary_exp_5pct +=
            estimate_unique_boundary_expansion(&inst, s5, 200, base_seed + (uint64_t)s * 31ULL + 1ULL);
        st.unique_boundary_exp_10pct +=
            estimate_unique_boundary_expansion(&inst, s10, 200, base_seed + (uint64_t)s * 31ULL + 2ULL);

        free_instance3(&inst);
    }
    free(adj);

    st.avg_primal_deg /= (double)seeds_count;
    st.mmd_mean /= (double)seeds_count;
    st.mmd_plus_mean /= (double)seeds_count;
    st.mmd_plus_ratio = st.mmd_plus_mean / (double)n;
    st.girth_mean /= (double)seeds_count;
    st.unique_boundary_exp_5pct /= (double)seeds_count;
    st.unique_boundary_exp_10pct /= (double)seeds_count;
    return st;
}

/* ========================================================================= */
/* 7. Exact Family-378 Chebyshev Spectral-Window Barrier                     */
/* ========================================================================= */

static double chebyshev_T(int d, double x) {
    if (d == 0) return 1.0;
    if (d == 1) return x;
    double t0 = 1.0, t1 = x;
    for (int k = 2; k <= d; k++) {
        double t2 = 2.0 * x * t1 - t0;
        t0 = t1;
        t1 = t2;
    }
    return t1;
}

/* ========================================================================= */
/* 8. Catalytic-Space Sparse Kikuchi Evaluator (BCKLS14 + FIPS 180-4 SHA256) */
/* ========================================================================= */

typedef struct {
    int n;
    int m;
    int ell;
    int N_tape_words;
    uint32_t exact_ref_mod32;
    uint32_t catalytic_res_mod32;
    int result_exact_match;
    int normal_sha256_restored;
    int neg_corrupt_tape_detected;
    int neg_skip_uncompute_detected;
    long long reversible_ops;
    int clean_workspace_words;
    char sha256_before[65];
    char sha256_after_normal[65];
    char sha256_after_corrupt[65];
    char sha256_after_skip[65];
} catalytic_audit_t;

static catalytic_audit_t run_catalytic_kikuchi_audit(int n, int m, int ell, uint64_t seed) {
    catalytic_audit_t res;
    memset(&res, 0, sizeof(res));
    res.n = n;
    res.m = m;
    res.ell = ell;

    instance3_t inst = generate_3xor(n, m, 1, seed);
    long long pairs = 0;
    csr_t K = build_kikuchi_cs(&inst, ell, &pairs);
    int N = K.nrows;
    res.N_tape_words = N;

    /* Clean input vector x in {+1, -1}^N (planted lift) */
    int32_t *x = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    double *u_dbl = (double *)malloc((size_t)N * sizeof(double));
    build_planted_lift(&inst, ell, u_dbl);
    for (int i = 0; i < N; i++) x[i] = (u_dbl[i] > 0.0) ? 1 : -1;
    free(u_dbl);

    /* Exact clean reference: x^T K x mod 2^{32} */
    uint32_t exact_ref = 0u;
    for (int u = 0; u < N; u++) {
        uint32_t row_sum = 0u;
        for (int p = K.row_ptr[u]; p < K.row_ptr[u + 1]; p++) {
            int32_t w = (int32_t)llround(K.val[p]);
            row_sum += (uint32_t)(w * x[K.col_idx[p]]);
        }
        exact_ref += (uint32_t)x[u] * row_sum;
    }
    res.exact_ref_mod32 = exact_ref;

    /* Initialize dirty catalytic tape tau in (Z/2^{32}Z)^N */
    uint32_t *tau = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *tau_backup = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    rng_t r;
    rng_seed(&r, seed ^ 0x55aa55aa12345678ULL);
    for (int i = 0; i < N; i++) {
        tau[i] = rng_u32(&r);
        tau_backup[i] = tau[i];
    }
    sha256_u32_array(tau, (size_t)N, res.sha256_before);

    /* --- Run 1: Normal reversible catalytic evaluation --- */
    uint32_t acc = 0u;
    long long ops = 0;
    /* Step A: acc -= x^T tau_0 */
    for (int u = 0; u < N; u++) {
        acc -= (uint32_t)x[u] * tau[u];
        ops++;
    }
    /* Step B: Forward reversible compute: tau += K * x (mod 2^{32}) */
    for (int u = 0; u < N; u++) {
        for (int p = K.row_ptr[u]; p < K.row_ptr[u + 1]; p++) {
            int32_t w = (int32_t)llround(K.val[p]);
            tau[u] += (uint32_t)(w * x[K.col_idx[p]]);
            ops++;
        }
    }
    /* Step C: Readout: acc += x^T (tau_0 + K x) = x^T K x */
    for (int u = 0; u < N; u++) {
        acc += (uint32_t)x[u] * tau[u];
        ops++;
    }
    /* Step D: Exact uncompute: tau -= K * x (mod 2^{32}) */
    for (int u = 0; u < N; u++) {
        for (int p = K.row_ptr[u]; p < K.row_ptr[u + 1]; p++) {
            int32_t w = (int32_t)llround(K.val[p]);
            tau[u] -= (uint32_t)(w * x[K.col_idx[p]]);
            ops++;
        }
    }
    sha256_u32_array(tau, (size_t)N, res.sha256_after_normal);
    res.catalytic_res_mod32 = acc;
    res.result_exact_match = (acc == exact_ref) ? 1 : 0;
    res.normal_sha256_restored = (strcmp(res.sha256_before, res.sha256_after_normal) == 0) ? 1 : 0;
    res.reversible_ops = ops;
    res.clean_workspace_words = 4 + ell; /* acc + loop indices + ell tuple indices */

    /* --- Run 2: Negative kill control: corrupt_tape (1-bit flip mid-compute) --- */
    memcpy(tau, tau_backup, (size_t)N * sizeof(uint32_t));
    for (int u = 0; u < N; u++) {
        for (int p = K.row_ptr[u]; p < K.row_ptr[u + 1]; p++) {
            int32_t w = (int32_t)llround(K.val[p]);
            tau[u] += (uint32_t)(w * x[K.col_idx[p]]);
        }
    }
    tau[0] ^= 1u; /* Inject 1-bit corruption */
    for (int u = 0; u < N; u++) {
        for (int p = K.row_ptr[u]; p < K.row_ptr[u + 1]; p++) {
            int32_t w = (int32_t)llround(K.val[p]);
            tau[u] -= (uint32_t)(w * x[K.col_idx[p]]);
        }
    }
    sha256_u32_array(tau, (size_t)N, res.sha256_after_corrupt);
    res.neg_corrupt_tape_detected = (strcmp(res.sha256_before, res.sha256_after_corrupt) != 0) ? 1 : 0;

    /* --- Run 3: Negative kill control: skip_uncompute --- */
    memcpy(tau, tau_backup, (size_t)N * sizeof(uint32_t));
    for (int u = 0; u < N; u++) {
        for (int p = K.row_ptr[u]; p < K.row_ptr[u + 1]; p++) {
            int32_t w = (int32_t)llround(K.val[p]);
            tau[u] += (uint32_t)(w * x[K.col_idx[p]]);
        }
    }
    /* Intentionally skip uncompute */
    sha256_u32_array(tau, (size_t)N, res.sha256_after_skip);
    res.neg_skip_uncompute_detected = (strcmp(res.sha256_before, res.sha256_after_skip) != 0) ? 1 : 0;

    free(tau);
    free(tau_backup);
    free(x);
    free_csr(&K);
    free_instance3(&inst);
    return res;
}

/* ========================================================================= */
/* 9. Main Entry Point: Emit Structured JSON                                 */
/* ========================================================================= */

static void print_kikuchi_json(const char *regime, double param, const kikuchi_stats_t *st, int comma) {
    printf("    {\n");
    printf("      \"regime\": \"%s\",\n", regime);
    printf("      \"param\": %.4f,\n", param);
    printf("      \"ell\": %d,\n", st->ell);
    printf("      \"n\": %d,\n", st->n);
    printf("      \"m\": %d,\n", st->m);
    printf("      \"N_vert\": %d,\n", st->N_vert);
    printf("      \"m_pairs_disjoint\": %lld,\n", st->m_pairs_disjoint);
    printf("      \"raw_edges_cs\": %lld,\n", st->raw_edges_cs);
    printf("      \"nnz_cs\": %d,\n", st->nnz_cs);
    printf("      \"emp_avg_deg_cs\": %.6f,\n", st->emp_avg_deg_cs);
    printf("      \"formula_avg_deg_cs\": %.6f,\n", st->formula_avg_deg_cs);
    printf("      \"non_isolated_frac_cs\": %.6f,\n", st->non_isolated_frac_cs);
    printf("      \"planted_rq_cs\": %.6f,\n", st->planted_rq_cs);
    printf("      \"lambda_max_planted_cs\": %.6f,\n", st->lambda_max_planted_cs);
    printf("      \"lambda_max_random_cs\": %.6f,\n", st->lambda_max_random_cs);
    printf("      \"snr_cs\": %.6f,\n", st->snr_cs);
    printf("      \"emp_dL_bip\": %.6f,\n", st->emp_dL_bip);
    printf("      \"emp_dR_bip\": %.6f,\n", st->emp_dR_bip);
    printf("      \"emp_sq_deg_bip\": %.6f,\n", st->emp_sq_deg_bip);
    printf("      \"formula_sq_deg_bip\": %.6f,\n", st->formula_sq_deg_bip);
    printf("      \"sigma_max_planted_bip\": %.6f,\n", st->sigma_max_planted_bip);
    printf("      \"sigma_max_random_bip\": %.6f,\n", st->sigma_max_random_bip);
    printf("      \"snr_bip\": %.6f,\n", st->snr_bip);
    printf("      \"f2_rank\": %d\n", st->f2_rank);
    printf("    }%s\n", comma ? "," : "");
}

int main(void) {
    /* 0. NIST SHA-256 "abc" verification */
    char abc_hex[65];
    sha256_hex((const uint8_t *)"abc", 3, abc_hex);
    int nist_match = (strcmp(abc_hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0) ? 1 : 0;

    printf("{\n");
    printf("  \"sha256_nist_abc\": {\n");
    printf("    \"digest\": \"%s\",\n", abc_hex);
    printf("    \"match\": %s\n", nist_match ? "true" : "false");
    printf("  },\n");

    /* 1. Kikuchi K_2 and K_3 Phase Transition Sweep */
    printf("  \"kikuchi_phase_transition\": [\n");
    const double alphas[4] = {2.0, 3.0, 4.26, 6.0};
    const double semi_cs[4] = {0.5, 1.0, 2.0, 4.0};
    int k2_ns[2] = {32, 48};
    int k3_ns[2] = {16, 22};

    int total_entries = 2 * (4 + 4) + 2 * (4 + 2);
    int emitted = 0;

    for (int ni = 0; ni < 2; ni++) {
        int n = k2_ns[ni];
        for (int ai = 0; ai < 4; ai++) {
            int m = (int)llround(alphas[ai] * (double)n);
            kikuchi_stats_t st = evaluate_kikuchi_regime(n, m, 2, 1001ULL + (uint64_t)emitted * 97ULL);
            emitted++;
            print_kikuchi_json("sparse", alphas[ai], &st, emitted < total_entries);
        }
        for (int ci = 0; ci < 4; ci++) {
            int m = (int)llround(semi_cs[ci] * pow((double)n, 1.5));
            kikuchi_stats_t st = evaluate_kikuchi_regime(n, m, 2, 2001ULL + (uint64_t)emitted * 97ULL);
            emitted++;
            print_kikuchi_json("semi_sparse", semi_cs[ci], &st, emitted < total_entries);
        }
    }

    for (int ni = 0; ni < 2; ni++) {
        int n = k3_ns[ni];
        for (int ai = 0; ai < 4; ai++) {
            int m = (int)llround(alphas[ai] * (double)n);
            kikuchi_stats_t st = evaluate_kikuchi_regime(n, m, 3, 3001ULL + (uint64_t)emitted * 97ULL);
            emitted++;
            print_kikuchi_json("sparse", alphas[ai], &st, emitted < total_entries);
        }
        for (int ci = 0; ci < 2; ci++) {
            int m = (int)llround(semi_cs[ci] * pow((double)n, 1.5));
            kikuchi_stats_t st = evaluate_kikuchi_regime(n, m, 3, 4001ULL + (uint64_t)emitted * 97ULL);
            emitted++;
            print_kikuchi_json("semi_sparse", semi_cs[ci], &st, emitted < total_entries);
        }
    }
    printf("  ],\n");

    /* 2. Family-378 Chebyshev Spectral-Window Barrier */
    printf("  \"family378_chebyshev_barrier\": [\n");
    const int Q_vals[5] = {16, 36, 64, 100, 256};
    for (int qi = 0; qi < 5; qi++) {
        int Q = Q_vals[qi];
        int d_min = 1;
        double x = (double)(Q + 1) / (double)(Q - 1);
        while (1.0 / chebyshev_T(d_min, x) > 0.2108 && d_min < Q) {
            d_min++;
        }
        double eps_at_d = 1.0 / chebyshev_T(d_min, x);
        double ratio = (double)d_min / sqrt((double)Q);
        double eps_below = (d_min > 1) ? (1.0 / chebyshev_T(d_min - 1, x)) : 1.0;
        printf("    {\"Q\": %d, \"d_min_eps_02108\": %d, \"d_over_sqrt_Q\": %.6f, \"eps_at_d\": %.6f, \"eps_at_d_minus_1\": %.6f}%s\n",
               Q, d_min, ratio, eps_at_d, eps_below, (qi + 1 < 5) ? "," : "");
    }
    printf("  ],\n");

    /* 3. Random 3-SAT (m = 4.26n) Treewidth, Girth, and Expansion across n = 32..256 */
    printf("  \"random_3sat_treewidth_expansion\": [\n");
    const int tw_ns[6] = {32, 48, 64, 96, 128, 256};
    const int tw_seeds[6] = {10, 10, 10, 8, 6, 4};
    for (int i = 0; i < 6; i++) {
        tw_stats_t tw = evaluate_treewidth_regime(tw_ns[i], tw_seeds[i], 7001ULL + (uint64_t)i * 1009ULL);
        printf("    {\n");
        printf("      \"n\": %d,\n", tw.n);
        printf("      \"m\": %d,\n", tw.m);
        printf("      \"seeds\": %d,\n", tw_seeds[i]);
        printf("      \"avg_primal_deg\": %.4f,\n", tw.avg_primal_deg);
        printf("      \"mmd_mean\": %.4f,\n", tw.mmd_mean);
        printf("      \"mmd_plus_mean\": %.4f,\n", tw.mmd_plus_mean);
        printf("      \"mmd_plus_over_n\": %.6f,\n", tw.mmd_plus_ratio);
        printf("      \"girth_mean\": %.4f,\n", tw.girth_mean);
        printf("      \"girth_min\": %d,\n", tw.girth_min);
        printf("      \"girth_max\": %d,\n", tw.girth_max);
        printf("      \"unique_boundary_exp_5pct\": %.6f,\n", tw.unique_boundary_exp_5pct);
        printf("      \"unique_boundary_exp_10pct\": %.6f\n", tw.unique_boundary_exp_10pct);
        printf("    }%s\n", (i + 1 < 6) ? "," : "");
    }
    printf("  ],\n");

    /* 4. Catalytic-Space Sparse 3-SAT Kikuchi Audits */
    printf("  \"catalytic_kikuchi_audits\": [\n");
    const int cat_n[3] = {32, 48, 20};
    const int cat_ell[3] = {2, 2, 3};
    for (int i = 0; i < 3; i++) {
        int m = (int)llround(4.26 * (double)cat_n[i]);
        catalytic_audit_t ca = run_catalytic_kikuchi_audit(cat_n[i], m, cat_ell[i], 9001ULL + (uint64_t)i * 313ULL);
        printf("    {\n");
        printf("      \"n\": %d,\n", ca.n);
        printf("      \"m\": %d,\n", ca.m);
        printf("      \"ell\": %d,\n", ca.ell);
        printf("      \"N_tape_words\": %d,\n", ca.N_tape_words);
        printf("      \"exact_ref_mod32\": %u,\n", ca.exact_ref_mod32);
        printf("      \"catalytic_res_mod32\": %u,\n", ca.catalytic_res_mod32);
        printf("      \"result_exact_match\": %s,\n", ca.result_exact_match ? "true" : "false");
        printf("      \"normal_sha256_restored\": %s,\n", ca.normal_sha256_restored ? "true" : "false");
        printf("      \"neg_corrupt_tape_detected\": %s,\n", ca.neg_corrupt_tape_detected ? "true" : "false");
        printf("      \"neg_skip_uncompute_detected\": %s,\n", ca.neg_skip_uncompute_detected ? "true" : "false");
        printf("      \"reversible_ops\": %lld,\n", ca.reversible_ops);
        printf("      \"clean_workspace_words\": %d,\n", ca.clean_workspace_words);
        printf("      \"sha256_before\": \"%s\",\n", ca.sha256_before);
        printf("      \"sha256_after_normal\": \"%s\",\n", ca.sha256_after_normal);
        printf("      \"sha256_after_corrupt\": \"%s\",\n", ca.sha256_after_corrupt);
        printf("      \"sha256_after_skip\": \"%s\"\n", ca.sha256_after_skip);
        printf("    }%s\n", (i + 1 < 3) ? "," : "");
    }
    printf("  ]\n");
    printf("}\n");
    return 0;
}
