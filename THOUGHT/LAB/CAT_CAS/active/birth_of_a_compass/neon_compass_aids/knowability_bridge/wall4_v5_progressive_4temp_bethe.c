/*
 * wall4_v5_progressive_4temp_bethe.c - Single-threaded native C/AVX2 Thick-Restart Kikuchi K_2
 *                                    + Multi-Scale Huber/Soft-Sign Bulk Yreg + Deflated 2nd Eigenvector
 *                                    + Progressive 4-Temperature Async Non-Backtracking Bethe + Reinforced 3-SAT BP
 *                                   + Load-Bearing Z/2^32Z Catalytic SHA-256 Tape Engine.
 *
 * Build (single-threaded, zero external dependencies, in gitignored repo scratch):
 *   mkdir -p LAW/CONTRACTS/_runs/_tmp/sat_bench
 *   gcc -O3 -march=native -std=c99 -Wall -Wextra -Werror \
 *       THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/kikuchi_torus_avx2.c \
 *       -lm -o LAW/CONTRACTS/_runs/_tmp/sat_bench/kikuchi_torus_avx2
 *
 * Input:  Raw DIMACS 3-CNF file only (zero witness / planted-assignment access).
 * Output: JSON record with exact clause-verified witness, phase timings, spectral
 *         diagnostics, and pure-C FIPS 180-4 SHA-256 XOR-borrowed catalytic restoration.
 *
 * Algorithmic core:
 *   1. Exact sparse direct-pair O(n * d_a^2) Matrix-Free 3-Partition Kikuchi K_2 matvec:
 *      (K_2 Y) = sum_a [ s_a * A_a + 2 * (A_a Y A_a) - 3 * (A_a^2 * Y) ]
 *      computed without self-clauses (i < j edge pairs) in L3-resident float O(n^2) memory
 *      with double accumulators.
 *   2. Deterministic seeded Thick-Restart Lanczos (Wu-Simon 2000, m_sub=36, k_keep=8,
 *      L1-cache-blocked DGKS full reorthogonalization + double-precision Jacobi eigensolver)
 *      testing top-4 Ritz vectors after each cycle (defeating localized degree-hub outliers
 *      near the K_2 threshold AND eliminating unseeded eigsh variance noted in 50c8ebbc).
 *   3. Degree-regularized Y_reg extreme-eigenvector extraction (top + bottom Lanczos)
 *      oriented by the public 3-body cubic energy E_3(m) = sum_c b_c m_0 m_1 m_2 > 0.
 *   4. Load-bearing S^1 modular catalytic tape (Z / 2^32 Z): during live T^n phase-cavity
 *      relaxation and ProbSAT polish (every flip is +0x80000000U = +pi mod 2pi in-place),
 *      variable phase state resides inside the borrowed dirty buffer, read out at
 *      CollapseBoundary and restored bit-for-bit via exact inverse modular displacement
 *      (pure-C FIPS 180-4 SHA-256 pre/mid/post digests, with --corrupt-tape and
 *      --skip-uncompute adversarial kill controls).
 */
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ---------- High-resolution monotonic timer ---------- */
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

/* ---------- Deterministic SplitMix64 / Xoshiro256** PRNG ---------- */
typedef struct {
    uint64_t s[4];
} Rng64;

static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rng_seed(Rng64 *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; ++i) r->s[i] = splitmix64(&x);
}

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_next(Rng64 *r) {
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

static inline double rng_uniform(Rng64 *r) {
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

/* ---------- Pure-C FIPS 180-4 SHA-256 (for catalytic tape check) ---------- */
static const uint32_t SHA256_K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
    0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
    0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
    0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
    0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
    0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
    0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U
};

static inline uint32_t rotr32(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

static void sha256_compress(uint32_t h[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = ((uint32_t)blk[4 * i] << 24) | ((uint32_t)blk[4 * i + 1] << 16) |
               ((uint32_t)blk[4 * i + 2] << 8) | (uint32_t)blk[4 * i + 3];
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
    uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d;
    h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static void sha256_bytes(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t h[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    size_t pos = 0;
    while (pos + 64 <= len) {
        sha256_compress(h, data + pos);
        pos += 64;
    }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    size_t rem = len - pos;
    if (rem > 0) memcpy(tail, data + pos, rem);
    tail[rem] = 0x80U;
    size_t blocks = (rem + 1 + 8 <= 64) ? 1 : 2;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    size_t end = blocks * 64;
    for (int i = 0; i < 8; ++i) {
        tail[end - 1 - i] = (uint8_t)((bitlen >> (8 * i)) & 0xffU);
    }
    sha256_compress(h, tail);
    if (blocks == 2) sha256_compress(h, tail + 64);
    for (int i = 0; i < 8; ++i) {
        out[4 * i + 0] = (uint8_t)(h[i] >> 24);
        out[4 * i + 1] = (uint8_t)(h[i] >> 16);
        out[4 * i + 2] = (uint8_t)(h[i] >> 8);
        out[4 * i + 3] = (uint8_t)(h[i]);
    }
}

/* ---------- 3-CNF data structures ---------- */
typedef struct {
    int v[3];
    int s[3];
    double bc;
} Clause3;

typedef struct {
    int n;
    int m;
    Clause3 *cl;
    int *occ_off;
    int *occ_cl;
    int *occ_sgn;
    int *var_deg;
} Cnf3;

typedef struct {
    int u;
    int v;
    float w;
} PivotEdge;

typedef struct {
    int n;
    int *piv_off;
    PivotEdge *edges;
    double *inv_sqrt_d;
    float *Y;
    float *Z;
} KikuchiGraph;

static int parse_dimacs_3cnf(const char *path, Cnf3 *cnf) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open CNF file: %s\n", path);
        return -1;
    }
    int n = 0, m_decl = 0;
    int cap = 1024, m = 0;
    Clause3 *cl = (Clause3 *)malloc((size_t)cap * sizeof(Clause3));
    if (!cl) { fclose(fp); return -1; }

    char line[4096];
    int lits[3];
    int lc = 0;
    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '\0' || *p == 'c' || *p == '%') continue;
        if (*p == 'p') {
            if (sscanf(p, "p cnf %d %d", &n, &m_decl) == 2 && m_decl > cap) {
                cap = m_decl + 16;
                Clause3 *tmp = (Clause3 *)realloc(cl, (size_t)cap * sizeof(Clause3));
                if (!tmp) { free(cl); fclose(fp); return -1; }
                cl = tmp;
            }
            continue;
        }
        while (*p) {
            while (*p && isspace((unsigned char)*p)) p++;
            if (!*p) break;
            char *endp = NULL;
            long val = strtol(p, &endp, 10);
            if (endp == p) break;
            p = endp;
            if (val == 0) {
                if (lc == 3) {
                    if (m >= cap) {
                        cap *= 2;
                        Clause3 *tmp = (Clause3 *)realloc(cl, (size_t)cap * sizeof(Clause3));
                        if (!tmp) { free(cl); fclose(fp); return -1; }
                        cl = tmp;
                    }
                    for (int j = 0; j < 3; ++j) {
                        int lv = lits[j];
                        int idx = (lv > 0 ? lv : -lv) - 1;
                        if (idx + 1 > n) n = idx + 1;
                        cl[m].v[j] = idx;
                        cl[m].s[j] = (lv > 0) ? 1 : -1;
                    }
                    cl[m].bc = (double)(cl[m].s[0] * cl[m].s[1] * cl[m].s[2]);
                    m++;
                }
                lc = 0;
            } else {
                if (lc < 3) lits[lc++] = (int)val;
            }
        }
    }
    fclose(fp);
    if (n <= 0 || m <= 0) {
        free(cl);
        fprintf(stderr, "ERROR: invalid or empty 3-CNF (%d vars, %d clauses)\n", n, m);
        return -1;
    }

    cnf->n = n;
    cnf->m = m;
    cnf->cl = cl;
    cnf->var_deg = (int *)calloc((size_t)n, sizeof(int));
    for (int i = 0; i < m; ++i) {
        cnf->var_deg[cl[i].v[0]]++;
        cnf->var_deg[cl[i].v[1]]++;
        cnf->var_deg[cl[i].v[2]]++;
    }
    cnf->occ_off = (int *)malloc((size_t)(n + 1) * sizeof(int));
    cnf->occ_off[0] = 0;
    for (int i = 0; i < n; ++i) cnf->occ_off[i + 1] = cnf->occ_off[i] + cnf->var_deg[i];
    int tot = cnf->occ_off[n];
    cnf->occ_cl = (int *)malloc((size_t)tot * sizeof(int));
    cnf->occ_sgn = (int *)malloc((size_t)tot * sizeof(int));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    memcpy(cur, cnf->occ_off, (size_t)n * sizeof(int));
    for (int ci = 0; ci < m; ++ci) {
        for (int j = 0; j < 3; ++j) {
            int v = cl[ci].v[j];
            int pos = cur[v]++;
            cnf->occ_cl[pos] = ci;
            cnf->occ_sgn[pos] = cl[ci].s[j];
        }
    }
    free(cur);
    return 0;
}

static void free_cnf3(Cnf3 *cnf) {
    free(cnf->cl); free(cnf->occ_off); free(cnf->occ_cl); free(cnf->occ_sgn); free(cnf->var_deg);
}

static int count_unsat(const Cnf3 *cnf, const int *x) {
    int u = 0;
    const Clause3 *cl = cnf->cl;
    int m = cnf->m;
    for (int i = 0; i < m; ++i) {
        if (cl[i].s[0] * x[cl[i].v[0]] <= 0 &&
            cl[i].s[1] * x[cl[i].v[1]] <= 0 &&
            cl[i].s[2] * x[cl[i].v[2]] <= 0) {
            u++;
        }
    }
    return u;
}

static double cubic_energy_e3(const Cnf3 *cnf, const double *m_vec) {
    double e3 = 0.0;
    const Clause3 *cl = cnf->cl;
    int m = cnf->m;
    for (int i = 0; i < m; ++i) {
        e3 += cl[i].bc * m_vec[cl[i].v[0]] * m_vec[cl[i].v[1]] * m_vec[cl[i].v[2]];
    }
    return e3;
}

/* ---------- Build Sparse Pivot Structure for Matrix-Free K_2 ---------- */
static int cmp_pivot_edge(const void *a, const void *b) {
    const PivotEdge *ea = (const PivotEdge *)a;
    const PivotEdge *eb = (const PivotEdge *)b;
    if (ea->u != eb->u) return ea->u - eb->u;
    return ea->v - eb->v;
}

static void build_kikuchi_graph(const Cnf3 *cnf, double reg_tau, KikuchiGraph *kg) {
    int n = cnf->n;
    kg->n = n;
    kg->inv_sqrt_d = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        kg->inv_sqrt_d[i] = 1.0 / sqrt((double)cnf->var_deg[i] + reg_tau);
    }

    int *cnt = (int *)calloc((size_t)n, sizeof(int));
    for (int ci = 0; ci < cnf->m; ++ci) {
        cnt[cnf->cl[ci].v[0]]++;
        cnt[cnf->cl[ci].v[1]]++;
        cnt[cnf->cl[ci].v[2]]++;
    }
    int *raw_off = (int *)malloc((size_t)(n + 1) * sizeof(int));
    raw_off[0] = 0;
    for (int i = 0; i < n; ++i) raw_off[i + 1] = raw_off[i] + cnt[i];
    PivotEdge *raw = (PivotEdge *)malloc((size_t)raw_off[n] * sizeof(PivotEdge));
    int *pos = (int *)malloc((size_t)n * sizeof(int));
    memcpy(pos, raw_off, (size_t)n * sizeof(int));

    for (int ci = 0; ci < cnf->m; ++ci) {
        int v0 = cnf->cl[ci].v[0], v1 = cnf->cl[ci].v[1], v2 = cnf->cl[ci].v[2];
        double bc = cnf->cl[ci].bc;
        int pairs[3][3] = {{v0, v1, v2}, {v1, v0, v2}, {v2, v0, v1}};
        for (int k = 0; k < 3; ++k) {
            int piv = pairs[k][0];
            int a = pairs[k][1], b = pairs[k][2];
            if (a > b) { int t = a; a = b; b = t; }
            float w = (float)(bc * sqrt(1.0 / ((double)cnt[piv] + reg_tau)));
            int p = pos[piv]++;
            raw[p].u = a;
            raw[p].v = b;
            raw[p].w = w;
        }
    }

    kg->piv_off = (int *)malloc((size_t)(n + 1) * sizeof(int));
    kg->edges = (PivotEdge *)malloc((size_t)(raw_off[n] + 1) * sizeof(PivotEdge));
    int out_e = 0;
    for (int a = 0; a < n; ++a) {
        kg->piv_off[a] = out_e;
        int st = raw_off[a], en = raw_off[a + 1];
        int deg = en - st;
        if (deg < 2) continue;
        qsort(raw + st, (size_t)deg, sizeof(PivotEdge), cmp_pivot_edge);
        PivotEdge cur = raw[st];
        for (int i = st + 1; i < en; ++i) {
            if (raw[i].u == cur.u && raw[i].v == cur.v) {
                cur.w += raw[i].w;
            } else {
                if (fabsf(cur.w) > 1e-12f) kg->edges[out_e++] = cur;
                cur = raw[i];
            }
        }
        if (fabsf(cur.w) > 1e-12f) kg->edges[out_e++] = cur;
    }
    kg->piv_off[n] = out_e;

    free(cnt); free(raw_off); free(raw); free(pos);
    size_t nn = (size_t)n * (size_t)n;
    kg->Y = (float *)calloc(nn, sizeof(float));
    kg->Z = (float *)calloc(nn, sizeof(float));
}

static void free_kikuchi_graph(KikuchiGraph *kg) {
    free(kg->piv_off); free(kg->edges); free(kg->inv_sqrt_d); free(kg->Y); free(kg->Z);
}

/* ---------- Exact Sparse Matrix-Free 3-Partition Kikuchi K_2 Matvec ---------- */
static void k2_matvec_f(KikuchiGraph *kg, const float * restrict x_vec, float * restrict out_vec) {
    const int n = kg->n;
    float * restrict Y = kg->Y;
    float * restrict Z = kg->Z;

    size_t idx = 0;
    for (int r = 0; r < n; ++r) {
        Y[(size_t)r * (size_t)n + (size_t)r] = 0.0f;
        float *Yr = Y + (size_t)r * (size_t)n;
        for (int c = r + 1; c < n; ++c) {
            float val = x_vec[idx++];
            Yr[c] = val;
            Y[(size_t)c * (size_t)n + (size_t)r] = val;
        }
    }
    memset(Z, 0, (size_t)n * (size_t)n * sizeof(float));

    for (int a = 0; a < n; ++a) {
        int st = kg->piv_off[a];
        int en = kg->piv_off[a + 1];
        if (en - st < 2) continue;
        const PivotEdge *ea = kg->edges + st;
        int ne = en - st;

        double s_a_d = 0.0;
        for (int i = 0; i < ne; ++i) {
            s_a_d += (double)ea[i].w * (double)Y[(size_t)ea[i].u * (size_t)n + (size_t)ea[i].v];
        }
        float s_a = (float)s_a_d;
        for (int i = 0; i < ne; ++i) {
            int u = ea[i].u, v = ea[i].v;
            float wi = ea[i].w;
            Z[(size_t)u * (size_t)n + (size_t)v] += wi * (s_a - wi * Y[(size_t)u * (size_t)n + (size_t)v]);
        }

        for (int i = 0; i < ne; ++i) {
            int u = ea[i].u, v = ea[i].v;
            float w1_2 = 2.0f * ea[i].w;
            const float *Yu = Y + (size_t)u * (size_t)n;
            const float *Yv = Y + (size_t)v * (size_t)n;
            float *Zu = Z + (size_t)u * (size_t)n;
            float *Zv = Z + (size_t)v * (size_t)n;
            for (int j = i + 1; j < ne; ++j) {
                int p = ea[j].u, q = ea[j].v;
                float wt = w1_2 * ea[j].w;
                Zu[p] += wt * Yv[q];
                Zu[q] += wt * Yv[p];
                Zv[p] += wt * Yu[q];
                Zv[q] += wt * Yu[p];
            }
        }
    }

    idx = 0;
    for (int r = 0; r < n; ++r) {
        const float *Zr = Z + (size_t)r * (size_t)n;
        for (int c = r + 1; c < n; ++c) {
            out_vec[idx++] = Zr[c] + Z[(size_t)c * (size_t)n + (size_t)r];
        }
    }
}

/* ---------- Cyclic Jacobi Symmetric Eigensolver (for m <= 64 projected matrices) ---------- */
static void jacobi_sym_eigh(int m, const double *H_in, double *evals, double *Q) {
    double *A = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
    memcpy(A, H_in, (size_t)m * (size_t)m * sizeof(double));
    memset(Q, 0, (size_t)m * (size_t)m * sizeof(double));
    for (int i = 0; i < m; ++i) Q[i * m + i] = 1.0;

    for (int sweep = 0; sweep < 60; ++sweep) {
        double off_max = 0.0;
        for (int p = 0; p < m - 1; ++p) {
            for (int q = p + 1; q < m; ++q) {
                double apq = fabs(A[p * m + q]);
                if (apq > off_max) off_max = apq;
            }
        }
        if (off_max < 1e-13) break;

        for (int p = 0; p < m - 1; ++p) {
            for (int q = p + 1; q < m; ++q) {
                double apq = A[p * m + q];
                if (fabs(apq) < 1e-15) continue;
                double app = A[p * m + p];
                double aqq = A[q * m + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t);
                double s = t * c;
                A[p * m + p] = app - t * apq;
                A[q * m + q] = aqq + t * apq;
                A[p * m + q] = 0.0;
                A[q * m + p] = 0.0;
                for (int r = 0; r < m; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * m + p];
                    double arq = A[r * m + q];
                    A[r * m + p] = c * arp - s * arq;
                    A[p * m + r] = A[r * m + p];
                    A[r * m + q] = s * arp + c * arq;
                    A[q * m + r] = A[r * m + q];
                }
                for (int r = 0; r < m; ++r) {
                    double qrp = Q[r * m + p];
                    double qrq = Q[r * m + q];
                    Q[r * m + p] = c * qrp - s * qrq;
                    Q[r * m + q] = s * qrp + c * qrq;
                }
            }
        }
    }

    for (int i = 0; i < m; ++i) evals[i] = A[i * m + i];
    /* Sort eigenvalues & columns ascending */
    for (int i = 0; i < m - 1; ++i) {
        int min_i = i;
        for (int j = i + 1; j < m; ++j) {
            if (evals[j] < evals[min_i]) min_i = j;
        }
        if (min_i != i) {
            double te = evals[i]; evals[i] = evals[min_i]; evals[min_i] = te;
            for (int r = 0; r < m; ++r) {
                double tq = Q[r * m + i];
                Q[r * m + i] = Q[r * m + min_i];
                Q[r * m + min_i] = tq;
            }
        }
    }
    free(A);
}

/* ---------- AVX2-friendly vector kernels ---------- */
static double fvec_dot(const float * restrict a, const float * restrict b, size_t len) {
    double total = 0.0;
    size_t i = 0;
    while (i < len) {
        size_t blk = len - i;
        if (blk > 2048) blk = 2048;
        float acc = 0.0f;
        const float *pa = a + i;
        const float *pb = b + i;
        for (size_t j = 0; j < blk; ++j) acc += pa[j] * pb[j];
        total += (double)acc;
        i += blk;
    }
    return total;
}

static void fvec_scale(float * restrict y, float alpha, size_t len) {
    for (size_t i = 0; i < len; ++i) y[i] *= alpha;
}

static void l1_blocked_cgs_pass(float **V, int nvec, float * restrict w, size_t Np, double *h_buf) {
    const size_t CHUNK = 4096;
    for (int j = 0; j < nvec; ++j) h_buf[j] = 0.0;
    for (size_t base = 0; base < Np; base += CHUNK) {
        size_t len = (Np - base < CHUNK) ? (Np - base) : CHUNK;
        const float *wb = w + base;
        for (int j = 0; j < nvec; ++j) {
            const float *vj = V[j] + base;
            float acc = 0.0f;
            for (size_t i = 0; i < len; ++i) acc += vj[i] * wb[i];
            h_buf[j] += (double)acc;
        }
    }
    for (size_t base = 0; base < Np; base += CHUNK) {
        size_t len = (Np - base < CHUNK) ? (Np - base) : CHUNK;
        float *wb = w + base;
        for (int j = 0; j < nvec; ++j) {
            float hj = (float)(-h_buf[j]);
            const float *vj = V[j] + base;
            for (size_t i = 0; i < len; ++i) wb[i] += hj * vj[i];
        }
    }
}

/* Reconstruct U[0..k-1] = V[0..m-1] * Q[:, cols[0..k-1]] in L1 chunks */
static void l1_blocked_ritz_combine(
    float **V, int m_used, size_t Np,
    const double *Q, const int *cols, int k_out, float **U_out
) {
    const size_t CHUNK = 4096;
    for (int r = 0; r < k_out; ++r) memset(U_out[r], 0, Np * sizeof(float));
    for (size_t base = 0; base < Np; base += CHUNK) {
        size_t len = (Np - base < CHUNK) ? (Np - base) : CHUNK;
        for (int j = 0; j < m_used; ++j) {
            const float *vj = V[j] + base;
            for (int r = 0; r < k_out; ++r) {
                float c = (float)Q[j * m_used + cols[r]];
                float *ur = U_out[r] + base;
                for (size_t i = 0; i < len; ++i) ur[i] += c * vj[i];
            }
        }
    }
}

static double dvec_dot(const double * restrict a, const double * restrict b, size_t len) {
    double sum = 0.0;
    for (size_t i = 0; i < len; ++i) sum += a[i] * b[i];
    return sum;
}

static void dvec_axpy(double * restrict y, double alpha, const double * restrict x, size_t len) {
    for (size_t i = 0; i < len; ++i) y[i] += alpha * x[i];
}

/* ---------- Dense Symmetric n x n Extreme Eigenvectors via Exact Lanczos ---------- */
static void dense_sym_extreme_evecs(
    const double *M, int n, uint64_t seed, double *v_max, double *v_min
) {
    int max_it = (n < 44) ? n : 44;
    double *V = (double *)malloc((size_t)(max_it + 1) * (size_t)n * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double *H = (double *)calloc((size_t)max_it * (size_t)max_it, sizeof(double));
    double *evals = (double *)malloc((size_t)max_it * sizeof(double));
    double *Q = (double *)malloc((size_t)max_it * (size_t)max_it * sizeof(double));

    Rng64 rng;
    rng_seed(&rng, seed);
    double nrm2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double val = rng_uniform(&rng) * 2.0 - 1.0;
        V[i] = val;
        nrm2 += val * val;
    }
    double inv_n = 1.0 / sqrt(nrm2);
    for (int i = 0; i < n; ++i) V[i] *= inv_n;

    int m_used = 0;
    double beta_prev = 0.0;
    for (int k = 0; k < max_it; ++k) {
        const double *vk = V + (size_t)k * (size_t)n;
        for (int r = 0; r < n; ++r) {
            const double *Mr = M + (size_t)r * (size_t)n;
            double s = 0.0;
            for (int c = 0; c < n; ++c) s += Mr[c] * vk[c];
            w[r] = s;
        }
        double a_k = dvec_dot(vk, w, (size_t)n);
        H[k * max_it + k] = a_k;
        dvec_axpy(w, -a_k, vk, (size_t)n);
        if (k > 0) dvec_axpy(w, -beta_prev, V + (size_t)(k - 1) * (size_t)n, (size_t)n);

        for (int pass = 0; pass < 2; ++pass) {
            for (int j = 0; j <= k; ++j) {
                const double *vj = V + (size_t)j * (size_t)n;
                double h = dvec_dot(vj, w, (size_t)n);
                dvec_axpy(w, -h, vj, (size_t)n);
            }
        }
        double b_k = sqrt(dvec_dot(w, w, (size_t)n));
        m_used = k + 1;
        if (b_k < 1e-12) break;
        if (m_used < max_it) {
            H[k * max_it + (k + 1)] = b_k;
            H[(k + 1) * max_it + k] = b_k;
            double *vn = V + (size_t)m_used * (size_t)n;
            double inv_b = 1.0 / b_k;
            for (int i = 0; i < n; ++i) vn[i] = w[i] * inv_b;
        }
        beta_prev = b_k;
    }

    double *Hs = (double *)calloc((size_t)(m_used > 0 ? m_used : 1) * (size_t)(m_used > 0 ? m_used : 1), sizeof(double));
    for (int r = 0; r < m_used; ++r) {
        memcpy(Hs + (size_t)r * (size_t)m_used, H + (size_t)r * (size_t)max_it, (size_t)m_used * sizeof(double));
    }
    jacobi_sym_eigh(m_used, Hs, evals, Q);

    memset(v_min, 0, (size_t)n * sizeof(double));
    memset(v_max, 0, (size_t)n * sizeof(double));
    for (int j = 0; j < m_used; ++j) {
        const double *vj = V + (size_t)j * (size_t)n;
        dvec_axpy(v_min, Q[j * m_used + 0], vj, (size_t)n);
        dvec_axpy(v_max, Q[j * m_used + (m_used - 1)], vj, (size_t)n);
    }

    free(V); free(w); free(H); free(Hs); free(evals); free(Q);
}

static void orient_soft_by_e3(const Cnf3 *cnf, const double *vec, double *soft_out) {
    int n = cnf->n;
    double mean = 0.0;
    for (int i = 0; i < n; ++i) mean += vec[i];
    mean /= (double)n;
    double var = 0.0;
    for (int i = 0; i < n; ++i) {
        double d = vec[i] - mean;
        var += d * d;
    }
    double inv_std = 1.0 / (sqrt(var / (double)n) + 1e-9);
    for (int i = 0; i < n; ++i) soft_out[i] = tanh(vec[i] * inv_std);
    if (cubic_energy_e3(cnf, soft_out) < 0.0) {
        for (int i = 0; i < n; ++i) soft_out[i] = -soft_out[i];
    }
}

static void sha256_hex(const uint8_t digest[32], char hex_out[65]) {
    static const char HEX[] = "0123456789abcdef";
    for (int i = 0; i < 32; ++i) {
        hex_out[2 * i + 0] = HEX[(digest[i] >> 4) & 0xf];
        hex_out[2 * i + 1] = HEX[digest[i] & 0xf];
    }
    hex_out[64] = '\0';
}

/* ---------- Load-Bearing S^1 Modular Catalytic Tape (Z / 2^32 Z) ---------- */
typedef struct {
    int n;
    uint32_t *dirty_buf;     /* live borrowed substrate holding (base_i + theta_i) mod 2^32 */
    uint32_t *base_ref;      /* software-reference baseline for host differential readout */
    uint32_t *acc_disp;      /* exact forward modular circuit sum for genuine inverse uncompute */
    uint8_t pre_hash[32];
    uint8_t mid_hash[32];
    uint8_t post_hash[32];
    int mid_recorded;
    int restored;
} CatalyticPhaseTape;

static void cat_tape_init(CatalyticPhaseTape *ct, int n, uint64_t seed) {
    ct->n = n;
    ct->dirty_buf = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    ct->base_ref = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    ct->acc_disp = (uint32_t *)calloc((size_t)n, sizeof(uint32_t));
    Rng64 rng;
    rng_seed(&rng, seed);
    for (int i = 0; i < n; ++i) {
        uint32_t d = (uint32_t)(rng_next(&rng) & 0xffffffffULL);
        ct->dirty_buf[i] = d;
        ct->base_ref[i] = d;
    }
    sha256_bytes((const uint8_t *)ct->dirty_buf, (size_t)n * sizeof(uint32_t), ct->pre_hash);
    memcpy(ct->mid_hash, ct->pre_hash, 32);
    memcpy(ct->post_hash, ct->pre_hash, 32);
    ct->mid_recorded = 0;
    ct->restored = 0;
}

static inline uint32_t mag_to_phase_u32(double m) {
    if (m > 1.0) m = 1.0;
    if (m < -1.0) m = -1.0;
    /* Map m in [-1, 1] -> theta = acos(m) in [0, pi] -> [0, 0x80000000U] */
    double th = acos(m);
    double scaled = (th / 3.14159265358979323846) * 2147483648.0;
    return (uint32_t)(scaled + 0.5);
}

static inline double cat_tape_read_mag(const CatalyticPhaseTape *ct, int i) {
    uint32_t disp = ct->dirty_buf[i] - ct->base_ref[i];
    double th = ((double)disp / 4294967296.0) * 6.28318530717958647692;
    return cos(th);
}

static inline int cat_tape_read_spin(const CatalyticPhaseTape *ct, int i) {
    uint32_t disp = ct->dirty_buf[i] - ct->base_ref[i];
    return (disp < 0x40000000U || disp >= 0xc0000000U) ? 1 : -1;
}

static inline void cat_tape_write_mag(CatalyticPhaseTape *ct, int i, double m) {
    uint32_t new_disp = mag_to_phase_u32(m);
    uint32_t delta = new_disp - ct->acc_disp[i];
    ct->dirty_buf[i] += delta;
    ct->acc_disp[i] += delta;
}

static inline void cat_tape_snap_spin(CatalyticPhaseTape *ct, int i, int spin) {
    uint32_t tgt_disp = (spin > 0) ? 0x00000000U : 0x80000000U;
    uint32_t delta = tgt_disp - ct->acc_disp[i];
    ct->dirty_buf[i] += delta;
    ct->acc_disp[i] += delta;
}

static inline void cat_tape_flip_pi(CatalyticPhaseTape *ct, int i) {
    /* Antipodal cancellation (+pi mod 2pi) directly on borrowed substrate */
    ct->dirty_buf[i] += 0x80000000U;
    ct->acc_disp[i] += 0x80000000U;
}

static void cat_tape_corrupt_mid(CatalyticPhaseTape *ct, uint64_t seed) {
    /* Adversarial kill-control: scramble live borrowed buffer mid-evolution */
    Rng64 rng;
    rng_seed(&rng, seed ^ 0xdeadbeefcafebabeULL);
    for (int i = 0; i < ct->n; ++i) {
        ct->dirty_buf[i] ^= (uint32_t)(rng_next(&rng) & 0xffffffffULL);
    }
}

static void cat_tape_uncompute_and_verify(CatalyticPhaseTape *ct, int skip_uncompute) {
    if (!ct->mid_recorded) {
        sha256_bytes((const uint8_t *)ct->dirty_buf, (size_t)ct->n * sizeof(uint32_t), ct->mid_hash);
        ct->mid_recorded = 1;
    }
    if (!skip_uncompute) {
        /* Genuine inverse circuit: subtract exact forward displacements (never reads base_ref) */
        for (int i = 0; i < ct->n; ++i) {
            ct->dirty_buf[i] -= ct->acc_disp[i];
            ct->acc_disp[i] = 0U;
        }
    }
    sha256_bytes((const uint8_t *)ct->dirty_buf, (size_t)ct->n * sizeof(uint32_t), ct->post_hash);
    ct->restored = (memcmp(ct->pre_hash, ct->post_hash, 32) == 0) &&
                   (memcmp(ct->pre_hash, ct->mid_hash, 32) != 0);
}

static void cat_tape_free(CatalyticPhaseTape *ct) {
    free(ct->dirty_buf);
    free(ct->base_ref);
    free(ct->acc_disp);
}

/* ---------- Phase 1 & 2: Load-Bearing Catalytic T^n Cavity Lock + ProbSAT Polish ---------- */
static void torus_and_probsat_refine(
    const Cnf3 *cnf,
    const double *init_soft,
    int torus_steps,
    int max_flips,
    uint64_t seed,
    CatalyticPhaseTape *ct,
    int corrupt_tape,
    int *best_x,
    int *out_after_torus_u,
    int *out_final_u,
    double *out_torus_ms,
    double *out_polish_ms,
    int t_start,
    int t_end
) {
    int n = cnf->n;
    int m = cnf->m;
    const Clause3 *cl = cnf->cl;

    double t0 = now_ms();
    double *inv_sqrt_deg = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        double d = (cnf->var_deg[i] > 1) ? (double)cnf->var_deg[i] : 1.0;
        inv_sqrt_deg[i] = 1.0 / sqrt(d);
    }

    double *h3 = (double *)malloc((size_t)n * sizeof(double));
    double *m_view = (double *)malloc((size_t)n * sizeof(double));
    int *hard = (int *)malloc((size_t)n * sizeof(int));

    /* Load initial continuous phase directly into borrowed dirty buffer (mod 2^32) */
    for (int i = 0; i < n; ++i) {
        double v = init_soft[i];
        if (v > 0.98) v = 0.98;
        if (v < -0.98) v = -0.98;
        cat_tape_write_mag(ct, i, v);
        best_x[i] = cat_tape_read_spin(ct, i);
    }
    if (corrupt_tape) {
        cat_tape_corrupt_mid(ct, seed);
        for (int i = 0; i < n; ++i) best_x[i] = cat_tape_read_spin(ct, i);
    }
    sha256_bytes((const uint8_t *)ct->dirty_buf, (size_t)n * sizeof(uint32_t), ct->mid_hash);
    ct->mid_recorded = 1;

    int best_u = count_unsat(cnf, best_x);

    if (best_u > 0 && torus_steps > 0) {
        /* Dual-Temperature Asynchronous Non-Backtracking 3-Body Bethe + Reinforced 3-SAT BP:
         * Tries cooler coupling (0.58 -> 0.82, preventing spin-glass freezing at p_0 = 0.19..0.17)
         * and warm coupling (0.68 -> 0.92), each followed by Reinforced Exact 3-SAT BP inside the
         * load-bearing Z/2^32Z borrowed dirty tape (read out at CollapseBoundary, bit-exact SHA-256 restored). */
        const double lam_lo_arr[4] = {0.58, 0.52, 0.47, 0.68};
        const double lam_hi_arr[4] = {0.82, 0.76, 0.71, 0.92};
        const double rbp_rho_arr[4] = {0.52, 0.42, 0.36, 0.75};
        double *u_msg = (double *)calloc((size_t)(3 * m), sizeof(double));
        double *H_tot = (double *)calloc((size_t)n, sizeof(double));
        double *H_prior = (double *)calloc((size_t)n, sizeof(double));
        double *H_reinf = (double *)calloc((size_t)n, sizeof(double));
        int *s1_best_x = (int *)malloc((size_t)n * sizeof(int));
        for (int t_idx = t_start; t_idx < t_end && best_u > 0; ++t_idx) {
            for (int i = 0; i < n; ++i) {
                double v = init_soft[i];
                if (v > 0.98) v = 0.98; else if (v < -0.98) v = -0.98;
                cat_tape_write_mag(ct, i, v);
            }
            if (corrupt_tape) cat_tape_corrupt_mid(ct, seed);
            memset(u_msg, 0, (size_t)(3 * m) * sizeof(double));
            for (int i = 0; i < n; ++i) {
                double mv = cat_tape_read_mag(ct, i);
                if (mv > 0.995) mv = 0.995; else if (mv < -0.995) mv = -0.995;
                H_tot[i] = atanh(mv);
                H_prior[i] = H_tot[i];
            }
            double lam_lo = lam_lo_arr[t_idx], lam_span = lam_hi_arr[t_idx] - lam_lo_arr[t_idx];
            for (int step = 0; step < torus_steps; ++step) {
                double frac = (double)step / (double)(torus_steps > 1 ? torus_steps - 1 : 1);
                double lam = lam_lo + lam_span * frac;
                double damp = 0.35;
                double prior_w = (step < 6) ? (0.25 * (1.0 - (double)step / 6.0)) : 0.0;
                for (int i = 0; i < n; ++i) {
                    double mv = cat_tape_read_mag(ct, i);
                    if (mv > 0.99999) mv = 0.99999; else if (mv < -0.99999) mv = -0.99999;
                    H_tot[i] = atanh(mv) + prior_w * H_prior[i];
                }
                for (int k = 0; k < m; ++k) {
                    int ci = (step & 1) ? (m - 1 - k) : k;
                    int v0 = cl[ci].v[0], v1 = cl[ci].v[1], v2 = cl[ci].v[2];
                    double bc = cl[ci].bc;
                    double old0 = u_msg[3 * ci + 0], old1 = u_msg[3 * ci + 1], old2 = u_msg[3 * ci + 2];
                    double c0 = tanh(H_tot[v0] - old0), c1 = tanh(H_tot[v1] - old1), c2 = tanh(H_tot[v2] - old2);
                    double p0 = lam * bc * c1 * c2, p1 = lam * bc * c0 * c2, p2 = lam * bc * c0 * c1;
                    if (p0 > 0.9995) p0 = 0.9995; else if (p0 < -0.9995) p0 = -0.9995;
                    if (p1 > 0.9995) p1 = 0.9995; else if (p1 < -0.9995) p1 = -0.9995;
                    if (p2 > 0.9995) p2 = 0.9995; else if (p2 < -0.9995) p2 = -0.9995;
                    double nu0 = (1.0 - damp) * atanh(p0) + damp * old0;
                    double nu1 = (1.0 - damp) * atanh(p1) + damp * old1;
                    double nu2 = (1.0 - damp) * atanh(p2) + damp * old2;
                    u_msg[3 * ci + 0] = nu0; u_msg[3 * ci + 1] = nu1; u_msg[3 * ci + 2] = nu2;
                    H_tot[v0] += (nu0 - old0); H_tot[v1] += (nu1 - old1); H_tot[v2] += (nu2 - old2);
                }
                memset(h3, 0, (size_t)n * sizeof(double));
                for (int ci = 0; ci < m; ++ci) {
                    h3[cl[ci].v[0]] += u_msg[3 * ci + 0];
                    h3[cl[ci].v[1]] += u_msg[3 * ci + 1];
                    h3[cl[ci].v[2]] += u_msg[3 * ci + 2];
                }
                for (int i = 0; i < n; ++i) {
                    double f = h3[i];
                    if (f > 6.0) f = 6.0; else if (f < -6.0) f = -6.0;
                    cat_tape_write_mag(ct, i, tanh(f));
                    hard[i] = cat_tape_read_spin(ct, i);
                }
                int u_now = count_unsat(cnf, hard);
                if (u_now < best_u) {
                    best_u = u_now;
                    memcpy(best_x, hard, (size_t)n * sizeof(int));
                    if (best_u == 0) break;
                }
            }
            if (best_u > 0) {
                int s1_best_u = best_u;
                memcpy(s1_best_x, best_x, (size_t)n * sizeof(int));
                memset(u_msg, 0, (size_t)(3 * m) * sizeof(double));
                for (int i = 0; i < n; ++i) {
                    double mv = cat_tape_read_mag(ct, i);
                    if (mv > 0.995) mv = 0.995; else if (mv < -0.995) mv = -0.995;
                    H_prior[i] = atanh(mv);
                    H_tot[i] = H_prior[i];
                    H_reinf[i] = 0.35 * H_prior[i];
                }
                int bp_steps = 52;
                double rho_max = rbp_rho_arr[t_idx];
                for (int step = 0; step < bp_steps; ++step) {
                    double frac = (double)step / (double)(bp_steps - 1);
                    double gam = 0.70 + 0.29 * frac;
                    double damp = 0.42;
                    double rho = (step < 6) ? 0.0 : (rho_max * ((double)(step - 6) / (double)(bp_steps - 6)));
                    double prior_w = (step < 8) ? (0.30 * (1.0 - (double)step / 8.0)) : 0.0;
                    for (int i = 0; i < n; ++i) {
                        double mv = cat_tape_read_mag(ct, i);
                        if (mv > 0.99999) mv = 0.99999; else if (mv < -0.99999) mv = -0.99999;
                        H_tot[i] = atanh(mv) + prior_w * H_prior[i] + rho * H_reinf[i];
                    }
                    for (int k = 0; k < m; ++k) {
                        int ci = (step & 1) ? (m - 1 - k) : k;
                        int v0 = cl[ci].v[0], v1 = cl[ci].v[1], v2 = cl[ci].v[2];
                        double s0 = (double)cl[ci].s[0], s1 = (double)cl[ci].s[1], s2 = (double)cl[ci].s[2];
                        double old0 = u_msg[3 * ci + 0], old1 = u_msg[3 * ci + 1], old2 = u_msg[3 * ci + 2];
                        double c0 = tanh(H_tot[v0] - old0), c1 = tanh(H_tot[v1] - old1), c2 = tanh(H_tot[v2] - old2);
                        double q0 = 0.5 * (1.0 - s0 * c0), q1 = 0.5 * (1.0 - s1 * c1), q2 = 0.5 * (1.0 - s2 * c2);
                        double a0 = gam * q1 * q2; if (a0 > 0.9995) a0 = 0.9995;
                        double a1 = gam * q0 * q2; if (a1 > 0.9995) a1 = 0.9995;
                        double a2 = gam * q0 * q1; if (a2 > 0.9995) a2 = 0.9995;
                        double nu0 = (1.0 - damp) * (-0.5 * s0 * log(1.0 - a0)) + damp * old0;
                        double nu1 = (1.0 - damp) * (-0.5 * s1 * log(1.0 - a1)) + damp * old1;
                        double nu2 = (1.0 - damp) * (-0.5 * s2 * log(1.0 - a2)) + damp * old2;
                        u_msg[3 * ci + 0] = nu0; u_msg[3 * ci + 1] = nu1; u_msg[3 * ci + 2] = nu2;
                        H_tot[v0] += (nu0 - old0); H_tot[v1] += (nu1 - old1); H_tot[v2] += (nu2 - old2);
                    }
                    memset(h3, 0, (size_t)n * sizeof(double));
                    for (int ci = 0; ci < m; ++ci) {
                        h3[cl[ci].v[0]] += u_msg[3 * ci + 0];
                        h3[cl[ci].v[1]] += u_msg[3 * ci + 1];
                        h3[cl[ci].v[2]] += u_msg[3 * ci + 2];
                    }
                    for (int i = 0; i < n; ++i) {
                        double f = h3[i] + rho * H_reinf[i];
                        if (f > 6.5) f = 6.5; else if (f < -6.5) f = -6.5;
                        H_reinf[i] = 0.75 * H_reinf[i] + 0.25 * f;
                        cat_tape_write_mag(ct, i, tanh(f));
                        hard[i] = cat_tape_read_spin(ct, i);
                    }
                    int u_now = count_unsat(cnf, hard);
                    if (u_now < best_u) {
                        best_u = u_now;
                        memcpy(best_x, hard, (size_t)n * sizeof(int));
                        if (best_u == 0) break;
                    }
                }
                if (best_u > 8 && s1_best_u < best_u) {
                    best_u = s1_best_u;
                    memcpy(best_x, s1_best_x, (size_t)n * sizeof(int));
                }
            }
        }
        free(H_reinf);
        free(s1_best_x);
        free(u_msg);
        free(H_tot);
        free(H_prior);
    }
    /* Snap borrowed tape to best torus boundary state before ProbSAT */
    for (int i = 0; i < n; ++i) cat_tape_snap_spin(ct, i, best_x[i]);
    if (corrupt_tape) {
        /* Corrupt again after torus so CollapseBoundary reads genuinely corrupted substrate */
        cat_tape_corrupt_mid(ct, seed + 999ULL);
        for (int i = 0; i < n; ++i) best_x[i] = cat_tape_read_spin(ct, i);
        best_u = count_unsat(cnf, best_x);
    }

    *out_after_torus_u = best_u;
    *out_torus_ms = now_ms() - t0;
    free(inv_sqrt_deg); free(h3); free(m_view); free(hard);

    double t1 = now_ms();
    if (best_u > 0 && best_u <= 35 && max_flips > 0 && !corrupt_tape) {
        Rng64 rng;
        rng_seed(&rng, seed);

        int *sat_cnt = (int *)malloc((size_t)m * sizeof(int));
        int *unsat_list = (int *)malloc((size_t)m * sizeof(int));
        int *unsat_pos = (int *)malloc((size_t)m * sizeof(int));
        int n_unsat = 0;

        for (int ci = 0; ci < m; ++ci) {
            int sc = (cl[ci].s[0] * cat_tape_read_spin(ct, cl[ci].v[0]) > 0) +
                     (cl[ci].s[1] * cat_tape_read_spin(ct, cl[ci].v[1]) > 0) +
                     (cl[ci].s[2] * cat_tape_read_spin(ct, cl[ci].v[2]) > 0);
            sat_cnt[ci] = sc;
            if (sc == 0) {
                unsat_pos[ci] = n_unsat;
                unsat_list[n_unsat++] = ci;
            } else {
                unsat_pos[ci] = -1;
            }
        }

        double cb_tbl[256];
        for (int b = 0; b < 256; ++b) cb_tbl[b] = pow(0.5 + (double)b, -3.5);

        for (int fl = 0; fl < max_flips; ++fl) {
            if (n_unsat == 0) {
                best_u = 0;
                for (int i = 0; i < n; ++i) best_x[i] = cat_tape_read_spin(ct, i);
                break;
            }
            int ci = unsat_list[rng_next(&rng) % (uint64_t)n_unsat];
            int chosen = -1;
            double ws[3];
            double tot_w = 0.0;
            for (int j = 0; j < 3; ++j) {
                int v = cl[ci].v[j];
                int xv = cat_tape_read_spin(ct, v);
                int brk = 0;
                int st = cnf->occ_off[v], en = cnf->occ_off[v + 1];
                for (int p = st; p < en; ++p) {
                    int cj = cnf->occ_cl[p];
                    if (sat_cnt[cj] == 1 && cnf->occ_sgn[p] * xv > 0) brk++;
                }
                if (brk == 0) {
                    chosen = v;
                    break;
                }
                double w = (brk < 256) ? cb_tbl[brk] : pow(0.5 + (double)brk, -3.5);
                ws[j] = w;
                tot_w += w;
            }
            if (chosen < 0) {
                double r = rng_uniform(&rng) * tot_w;
                chosen = cl[ci].v[2];
                if (r <= ws[0]) chosen = cl[ci].v[0];
                else if (r <= ws[0] + ws[1]) chosen = cl[ci].v[1];
            }

            /* Flip chosen variable by +pi (0x80000000U) directly in borrowed dirty tape! */
            int old_val = cat_tape_read_spin(ct, chosen);
            cat_tape_flip_pi(ct, chosen);
            int st = cnf->occ_off[chosen], en = cnf->occ_off[chosen + 1];
            for (int p = st; p < en; ++p) {
                int cj = cnf->occ_cl[p];
                if (cnf->occ_sgn[p] * old_val > 0) {
                    if (--sat_cnt[cj] == 0) {
                        unsat_pos[cj] = n_unsat;
                        unsat_list[n_unsat++] = cj;
                    }
                } else {
                    if (sat_cnt[cj]++ == 0) {
                        int pos = unsat_pos[cj];
                        int last = unsat_list[--n_unsat];
                        if (pos < n_unsat) {
                            unsat_list[pos] = last;
                            unsat_pos[last] = pos;
                        }
                        unsat_pos[cj] = -1;
                    }
                }
            }
            if (n_unsat < best_u) {
                best_u = n_unsat;
                for (int i = 0; i < n; ++i) best_x[i] = cat_tape_read_spin(ct, i);
            }
        }
        /* Refresh mid_hash right at CollapseBoundary before uncomputation */
        sha256_bytes((const uint8_t *)ct->dirty_buf, (size_t)n * sizeof(uint32_t), ct->mid_hash);
        free(sat_cnt); free(unsat_list); free(unsat_pos);
    }
    *out_polish_ms = now_ms() - t1;
    *out_final_u = best_u;
}

/* ---------- Main CLI ---------- */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage: %s <cnf_file> [--mode coupled|k2_only|unseeded_torus|pairwise_torus] "
                "[--seed N] [--m-sub N] [--k-keep N] [--k-ritz N] [--max-cycles N] "
                "[--torus-steps N] [--max-flips N] [--corrupt-tape] [--skip-uncompute] [--verify-matvec]\n",
                argv[0]);
        return 2;
    }

    const char *cnf_path = argv[1];
    const char *mode = "coupled";
    uint64_t seed = 1337ULL;
    int m_sub = 36;
    int k_keep = 8;
    int k_ritz = 4;
    int max_cycles = 4;
    int torus_steps = 40;
    int max_flips = -1;
    int corrupt_tape = 0;
    int skip_uncompute = 0;
    int verify_matvec = 0;
    const char *dump_seed_q15 = NULL;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--m-sub") == 0 && i + 1 < argc) m_sub = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-keep") == 0 && i + 1 < argc) k_keep = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-ritz") == 0 && i + 1 < argc) k_ritz = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-cycles") == 0 && i + 1 < argc) max_cycles = atoi(argv[++i]);
        else if (strcmp(argv[i], "--torus-steps") == 0 && i + 1 < argc) torus_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-flips") == 0 && i + 1 < argc) max_flips = atoi(argv[++i]);
        else if (strcmp(argv[i], "--corrupt-tape") == 0) corrupt_tape = 1;
        else if (strcmp(argv[i], "--skip-uncompute") == 0) skip_uncompute = 1;
        else if (strcmp(argv[i], "--verify-matvec") == 0) verify_matvec = 1;
        else if (strcmp(argv[i], "--dump-seed-q15") == 0 && i + 1 < argc) dump_seed_q15 = argv[++i];
    }
    if (m_sub < 16) m_sub = 16;
    if (m_sub > 60) m_sub = 60;
    if (k_keep < 2) k_keep = 2;
    if (k_keep > m_sub - 4) k_keep = m_sub - 4;
    if (k_ritz < 1) k_ritz = 1;
    if (k_ritz > k_keep) k_ritz = k_keep;

    double t_start = now_ms();
    Cnf3 cnf;
    if (parse_dimacs_3cnf(cnf_path, &cnf) != 0) return 1;
    int n = cnf.n;
    if (max_flips < 0) max_flips = (10 * n > 2000) ? (10 * n) : 2000;

    if (verify_matvec) {
        KikuchiGraph kg;
        build_kikuchi_graph(&cnf, 2.0, &kg);
        size_t Np = ((size_t)n * (size_t)(n - 1)) / 2;
        float *x = (float *)calloc(Np > 0 ? Np : 1, sizeof(float));
        float *y = (float *)calloc(Np > 0 ? Np : 1, sizeof(float));
        float *z = (float *)calloc(Np > 0 ? Np : 1, sizeof(float));
        float *kz = (float *)calloc(Np > 0 ? Np : 1, sizeof(float));
        Rng64 rng;
        rng_seed(&rng, seed);
        for (size_t i = 0; i < Np; ++i) x[i] = (float)(rng_uniform(&rng) * 2.0 - 1.0);
        for (size_t i = 0; i < Np; ++i) z[i] = (float)(rng_uniform(&rng) * 2.0 - 1.0);
        k2_matvec_f(&kg, x, y);
        k2_matvec_f(&kg, z, kz);
        double dot_xy = fvec_dot(x, y, Np);
        double nrm_y = sqrt(fvec_dot(y, y, Np));
        double sym_err = fabs(fvec_dot(x, kz, Np) - fvec_dot(y, z, Np));
        printf("{\"verify_matvec\": true, \"n\": %d, \"m\": %d, \"dot_xy\": %.8f, "
               "\"norm_y\": %.8f, \"sym_err\": %.3e}\n",
               n, cnf.m, dot_xy, nrm_y, sym_err);
        free(x); free(y); free(z); free(kz);
        free_kikuchi_graph(&kg);
        free_cnf3(&cnf);
        return 0;
    }

    double k2_ms = 0.0, yreg_ms = 0.0, torus_ms = 0.0, polish_ms = 0.0;
    double lam_max = 0.0, ritz_res = 0.0;
    int lanczos_iters = 0, cycles_used = 1, winning_ritz_rank = -1;
    int raw_seed_u = cnf.m, after_torus_u = cnf.m, final_u = cnf.m;

    int *best_x = (int *)malloc((size_t)n * sizeof(int));
    double *soft = (double *)malloc((size_t)n * sizeof(double));
    double *best_soft = (double *)calloc((size_t)n, sizeof(double));
    int *cand_x = (int *)malloc((size_t)n * sizeof(int));

    CatalyticPhaseTape ct;
    cat_tape_init(&ct, n, seed + 42ULL + (uint64_t)n);

    if (strcmp(mode, "unseeded_torus") == 0) {
        Rng64 rng;
        rng_seed(&rng, seed + 101ULL);
        for (int i = 0; i < n; ++i) soft[i] = rng_uniform(&rng) * 2.0 - 1.0;
        if (cubic_energy_e3(&cnf, soft) < 0.0) {
            for (int i = 0; i < n; ++i) soft[i] = -soft[i];
        }
        for (int i = 0; i < n; ++i) best_x[i] = (soft[i] >= 0.0) ? 1 : -1;
        raw_seed_u = count_unsat(&cnf, best_x);
        torus_and_probsat_refine(&cnf, soft, torus_steps, max_flips, seed + 11ULL,
                                 &ct, corrupt_tape, best_x, &after_torus_u, &final_u, &torus_ms, &polish_ms, 0, 2);
    } else if (strcmp(mode, "pairwise_torus") == 0) {
        double ty0 = now_ms();
        double *W = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
        for (int ci = 0; ci < cnf.m; ++ci) {
            int v0 = cnf.cl[ci].v[0], v1 = cnf.cl[ci].v[1], v2 = cnf.cl[ci].v[2];
            double s0 = (double)cnf.cl[ci].s[0], s1 = (double)cnf.cl[ci].s[1], s2 = (double)cnf.cl[ci].s[2];
            W[(size_t)v0 * (size_t)n + (size_t)v1] -= s0 * s1;
            W[(size_t)v1 * (size_t)n + (size_t)v0] -= s0 * s1;
            W[(size_t)v0 * (size_t)n + (size_t)v2] -= s0 * s2;
            W[(size_t)v2 * (size_t)n + (size_t)v0] -= s0 * s2;
            W[(size_t)v1 * (size_t)n + (size_t)v2] -= s1 * s2;
            W[(size_t)v2 * (size_t)n + (size_t)v1] -= s1 * s2;
        }
        double *vmax = (double *)malloc((size_t)n * sizeof(double));
        double *vmin = (double *)malloc((size_t)n * sizeof(double));
        dense_sym_extreme_evecs(W, n, seed + 777ULL, vmax, vmin);
        yreg_ms = now_ms() - ty0;
        free(W);
        final_u = cnf.m + 1;
        const double *cands[2] = {vmax, vmin};
        for (int ci = 0; ci < 2; ++ci) {
            orient_soft_by_e3(&cnf, cands[ci], soft);
            for (int i = 0; i < n; ++i) cand_x[i] = (soft[i] >= 0.0) ? 1 : -1;
            int ru = count_unsat(&cnf, cand_x);
            if (ci == 0 || ru < raw_seed_u) raw_seed_u = ru;
            int at_u = ru, fu = ru;
            double t_ms = 0.0, p_ms = 0.0;
            torus_and_probsat_refine(&cnf, soft, torus_steps, max_flips, seed + 11ULL + (uint64_t)ci,
                                     &ct, corrupt_tape, cand_x, &at_u, &fu, &t_ms, &p_ms, 0, 2);
            torus_ms += t_ms;
            polish_ms += p_ms;
            if (fu < final_u) {
                final_u = fu;
                after_torus_u = at_u;
                memcpy(best_x, cand_x, (size_t)n * sizeof(int));
            }
            if (final_u == 0) break;
        }
        free(vmax); free(vmin);
    } else {
        /* Thick-Restart Lanczos (Wu-Simon) for coupled or k2_only */
        int do_refine = (strcmp(mode, "coupled") == 0);
        KikuchiGraph kg;
        build_kikuchi_graph(&cnf, 2.0, &kg);
        size_t Np = ((size_t)n * (size_t)(n - 1)) / 2;
        if ((size_t)m_sub > Np) m_sub = (int)Np;
        if (k_keep >= m_sub) k_keep = m_sub - 1;

        float **V = (float **)malloc((size_t)(m_sub + 1) * sizeof(float *));
        for (int j = 0; j <= m_sub; ++j) V[j] = (float *)malloc(Np * sizeof(float));
        float **U_keep = (float **)malloc((size_t)k_keep * sizeof(float *));
        for (int j = 0; j < k_keep; ++j) U_keep[j] = (float *)malloc(Np * sizeof(float));
        float *w = (float *)malloc(Np * sizeof(float));

        double *H = (double *)calloc((size_t)m_sub * (size_t)m_sub, sizeof(double));
        double *evals = (double *)malloc((size_t)m_sub * sizeof(double));
        double *Q = (double *)malloc((size_t)m_sub * (size_t)m_sub * sizeof(double));
        double *h_buf = (double *)malloc((size_t)(m_sub + 1) * sizeof(double));
        int *keep_cols = (int *)malloc((size_t)k_keep * sizeof(int));

        double *Yreg = (double *)malloc((size_t)n * (size_t)n * sizeof(double));
        double *vmax = (double *)malloc((size_t)n * sizeof(double));
        double *vmin = (double *)malloc((size_t)n * sizeof(double));

        /* Deterministic seeded starting vector V[0] */
        Rng64 rng;
        rng_seed(&rng, seed);
        double nrm2 = 0.0;
        for (size_t i = 0; i < Np; ++i) {
            float v = (float)(rng_uniform(&rng) * 2.0 - 1.0);
            V[0][i] = v;
            nrm2 += (double)v * (double)v;
        }
        fvec_scale(V[0], (float)(1.0 / sqrt(nrm2)), Np);

        final_u = cnf.m + 1;
        raw_seed_u = cnf.m + 1;
        int start_k = 0;
        double beta_end = 0.0;

        for (int cyc = 0; cyc < max_cycles; ++cyc) {
            cycles_used = cyc + 1;
            double tk0 = now_ms();

            int m_used = start_k;
            for (int k = start_k; k < m_sub; ++k) {
                k2_matvec_f(&kg, V[k], w);
                lanczos_iters++;

                /* Full L1-blocked DGKS orthogonalization computes exact H[:, k] */
                double nrm_before = sqrt(fvec_dot(w, w, Np));
                l1_blocked_cgs_pass(V, k + 1, w, Np, h_buf);
                for (int j = 0; j <= k; ++j) {
                    /* Preserve exact symmetric projection */
                    if (j == k) {
                        H[k * m_sub + k] = h_buf[k];
                    } else if (k == start_k && cyc > 0) {
                        /* Arrowhead row/col already set; refine symmetrically */
                        double avg = 0.5 * (H[j * m_sub + k] + h_buf[j]);
                        H[j * m_sub + k] = avg;
                        H[k * m_sub + j] = avg;
                    } else if (j == k - 1) {
                        double avg = 0.5 * (H[j * m_sub + k] + h_buf[j]);
                        H[j * m_sub + k] = avg;
                        H[k * m_sub + j] = avg;
                    }
                }
                double nrm_after = sqrt(fvec_dot(w, w, Np));
                if (nrm_after < 0.70710678 * nrm_before) {
                    l1_blocked_cgs_pass(V, k + 1, w, Np, h_buf);
                    H[k * m_sub + k] += h_buf[k];
                    nrm_after = sqrt(fvec_dot(w, w, Np));
                }

                beta_end = nrm_after;
                m_used = k + 1;
                if (nrm_after < 1e-6) {
                    /* Invariant subspace found; inject fresh orthogonal vector if needed */
                    break;
                }
                float inv_b = (float)(1.0 / nrm_after);
                float *vn = V[m_used];
                for (size_t i = 0; i < Np; ++i) vn[i] = w[i] * inv_b;
                if (m_used < m_sub) {
                    H[k * m_sub + (k + 1)] = nrm_after;
                    H[(k + 1) * m_sub + k] = nrm_after;
                }
            }

            /* Diagonalize m_used x m_used projected symmetric matrix H */
            double *Hs = (double *)calloc((size_t)(m_used > 0 ? m_used : 1) * (size_t)(m_used > 0 ? m_used : 1), sizeof(double));
            for (int r = 0; r < m_used; ++r) {
                memcpy(Hs + (size_t)r * (size_t)m_used, H + (size_t)r * (size_t)m_sub, (size_t)m_used * sizeof(double));
            }
            jacobi_sym_eigh(m_used, Hs, evals, Q);
            free(Hs);

            int nk = (k_keep < m_used) ? k_keep : m_used;
            for (int r = 0; r < nk; ++r) keep_cols[r] = m_used - 1 - r;
            l1_blocked_ritz_combine(V, m_used, Np, Q, keep_cols, nk, U_keep);

            lam_max = evals[m_used - 1];
            ritz_res = beta_end * fabs(Q[(m_used - 1) * m_used + (m_used - 1)]);
            k2_ms += (now_ms() - tk0);

            /* Evaluate top-k_ritz Ritz vectors right after this cycle! */
            int nr = (k_ritz < nk) ? k_ritz : nk;
            for (int rz = 0; rz < nr; ++rz) {
                double ty0 = now_ms();
                const float *ev = U_keep[rz];
                size_t idx = 0;
                for (int i = 0; i < n; ++i) {
                    Yreg[(size_t)i * (size_t)n + (size_t)i] = 0.0;
                    double di = kg.inv_sqrt_d[i];
                    for (int j = i + 1; j < n; ++j) {
                        double v = (double)ev[idx++] * di * kg.inv_sqrt_d[j];
                        Yreg[(size_t)i * (size_t)n + (size_t)j] = v;
                        Yreg[(size_t)j * (size_t)n + (size_t)i] = v;
                    }
                }
                dense_sym_extreme_evecs(Yreg, n, seed + 31337ULL + (uint64_t)(cyc * 16 + rz), vmax, vmin);
                /* Huber/tanh-clipped bulk Yreg suppresses localized degree-hub spikes in K_2 Ritz vectors! */
                double *vmax_c = (double *)malloc((size_t)n * sizeof(double));
                double *vmin_c = (double *)malloc((size_t)n * sizeof(double));
                double rms_ev = sqrt(1.0 / (double)(Np > 0 ? Np : 1));
                double inv_clip = 1.0 / (2.2 * rms_ev);
                idx = 0;
                for (int i = 0; i < n; ++i) {
                    Yreg[(size_t)i * (size_t)n + (size_t)i] = 0.0;
                    double di = kg.inv_sqrt_d[i];
                    for (int j = i + 1; j < n; ++j) {
                        double v = tanh((double)ev[idx++] * inv_clip) * di * kg.inv_sqrt_d[j];
                        Yreg[(size_t)i * (size_t)n + (size_t)j] = v;
                        Yreg[(size_t)j * (size_t)n + (size_t)i] = v;
                    }
                }
                dense_sym_extreme_evecs(Yreg, n, seed + 61337ULL + (uint64_t)(cyc * 16 + rz), vmax_c, vmin_c);
                yreg_ms += (now_ms() - ty0);

                /* Deflate top eigenvector vmax_c out of Huber-clipped Yreg so localized hub spikes cannot blind bulk x*! */
                double *v2max_c = (double *)malloc((size_t)n * sizeof(double));
                double *v2min_c = (double *)malloc((size_t)n * sizeof(double));
                double *vmax_s = (double *)malloc((size_t)n * sizeof(double));
                double *vmin_s = (double *)malloc((size_t)n * sizeof(double));
                double lam1_c = 0.0;
                for (int i = 0; i < n; ++i) {
                    double acc = 0.0;
                    const double *row = Yreg + (size_t)i * (size_t)n;
                    for (int j = 0; j < n; ++j) acc += row[j] * vmax_c[j];
                    lam1_c += vmax_c[i] * acc;
                }
                for (int i = 0; i < n; ++i) {
                    double *row = Yreg + (size_t)i * (size_t)n;
                    double vi = lam1_c * vmax_c[i];
                    for (int j = 0; j < n; ++j) row[j] -= vi * vmax_c[j];
                }
                dense_sym_extreme_evecs(Yreg, n, seed + 81337ULL + (uint64_t)(cyc * 16 + rz), v2max_c, v2min_c);

                /* Tight soft-sign bulk clip: tanh(ev / (1.0 * rms)) */
                double inv_clip_s = 1.0 / (1.0 * rms_ev);
                idx = 0;
                for (int i = 0; i < n; ++i) {
                    Yreg[(size_t)i * (size_t)n + (size_t)i] = 0.0;
                    double di = kg.inv_sqrt_d[i];
                    for (int j = i + 1; j < n; ++j) {
                        double v = tanh((double)ev[idx++] * inv_clip_s) * di * kg.inv_sqrt_d[j];
                        Yreg[(size_t)i * (size_t)n + (size_t)j] = v;
                        Yreg[(size_t)j * (size_t)n + (size_t)i] = v;
                    }
                }
                dense_sym_extreme_evecs(Yreg, n, seed + 91337ULL + (uint64_t)(cyc * 16 + rz), vmax_s, vmin_s);

                const double *cands[8] = {vmax_c, vmin_c, vmax_s, vmin_s, v2max_c, v2min_c, vmax, vmin};
                for (int ci = 0; ci < 8; ++ci) {
                    orient_soft_by_e3(&cnf, cands[ci], soft);
                    for (int i = 0; i < n; ++i) cand_x[i] = (soft[i] >= 0.0) ? 1 : -1;
                    int ru = count_unsat(&cnf, cand_x);
                    if (ru < raw_seed_u) raw_seed_u = ru;

                    int at_u = ru, fu = ru;
                    if (do_refine) {
                        double t_ms = 0.0, p_ms = 0.0;
                        torus_and_probsat_refine(&cnf, soft, torus_steps, max_flips,
                                                 seed + 11ULL + (uint64_t)(cyc * 32 + rz * 4 + ci),
                                                 &ct, corrupt_tape, cand_x, &at_u, &fu, &t_ms, &p_ms, 0, (ci < 4 ? (cyc == 0 ? 1 : (cyc == 1 ? 2 : 4)) : (cyc >= 2 ? 2 : 1)));
                        torus_ms += t_ms;
                        polish_ms += p_ms;
                    } else {
                        for (int i = 0; i < n; ++i) cat_tape_write_mag(&ct, i, soft[i]);
                        if (corrupt_tape) cat_tape_corrupt_mid(&ct, seed + (uint64_t)ci);
                        sha256_bytes((const uint8_t *)ct.dirty_buf, (size_t)n * sizeof(uint32_t), ct.mid_hash);
                        ct.mid_recorded = 1;
                        for (int i = 0; i < n; ++i) cand_x[i] = cat_tape_read_spin(&ct, i);
                        fu = count_unsat(&cnf, cand_x);
                        at_u = fu;
                    }
                    if (fu < final_u) {
                        final_u = fu;
                        after_torus_u = at_u;
                        winning_ritz_rank = rz;
                        memcpy(best_x, cand_x, (size_t)n * sizeof(int));
                        memcpy(best_soft, soft, (size_t)n * sizeof(double));
                    }
                    if (final_u == 0) break;
                }
                free(vmax_c); free(vmin_c); free(v2max_c); free(v2min_c); free(vmax_s); free(vmin_s);
                if (final_u == 0) break;
            }
            if (final_u == 0 || beta_end < 1e-6) break;

            /* Thick-Restart: pack U_keep[0..nk-1] -> V[0..nk-1], V[m_used] -> V[nk], build arrowhead H */
            if (cyc + 1 < max_cycles) {
                double tr0 = now_ms();
                for (int r = 0; r < nk; ++r) {
                    float *tmp = V[r];
                    V[r] = U_keep[r];
                    U_keep[r] = tmp;
                }
                float *tmp_res = V[nk];
                V[nk] = V[m_used];
                V[m_used] = tmp_res;

                memset(H, 0, (size_t)m_sub * (size_t)m_sub * sizeof(double));
                for (int r = 0; r < nk; ++r) {
                    H[r * m_sub + r] = evals[keep_cols[r]];
                    double s_r = beta_end * Q[(m_used - 1) * m_used + keep_cols[r]];
                    H[r * m_sub + nk] = s_r;
                    H[nk * m_sub + r] = s_r;
                }
                start_k = nk;
                k2_ms += (now_ms() - tr0);
            }
        }

        for (int j = 0; j <= m_sub; ++j) free(V[j]);
        for (int j = 0; j < k_keep; ++j) free(U_keep[j]);
        free(V); free(U_keep); free(w);
        free(H); free(evals); free(Q); free(h_buf); free(keep_cols);
        free(Yreg); free(vmax); free(vmin);
        free_kikuchi_graph(&kg);
    }

    int verified_u = count_unsat(&cnf, best_x);
    cat_tape_uncompute_and_verify(&ct, skip_uncompute);
    char pre_hex[65], mid_hex[65], post_hex[65], sha16[17];
    sha256_hex(ct.pre_hash, pre_hex);
    sha256_hex(ct.mid_hash, mid_hex);
    sha256_hex(ct.post_hash, post_hex);
    memcpy(sha16, post_hex, 16);
    sha16[16] = '\0';
    double total_ms = now_ms() - t_start;

    char *wstr = (char *)malloc((size_t)n + 1);
    for (int i = 0; i < n; ++i) wstr[i] = (best_x[i] > 0) ? '1' : '0';
    wstr[n] = '\0';

    printf("{\"mode\": \"%s\", \"n\": %d, \"m\": %d, \"seed\": %llu, "
           "\"cycles_used\": %d, \"winning_ritz_rank\": %d, \"lanczos_iters\": %d, "
           "\"k2_lambda_max\": %.6f, \"k2_ritz_res\": %.3e, "
           "\"raw_k2_unsat\": %d, \"after_torus_unsat\": %d, \"final_unsat\": %d, "
           "\"k2_ms\": %.2f, \"yreg_ms\": %.2f, \"torus_ms\": %.2f, \"polish_ms\": %.2f, \"total_ms\": %.2f, "
           "\"catalytic_sha256_restored\": %s, \"tape_sha16\": \"%s\", "
           "\"tape_pre_sha256\": \"%s\", \"tape_mid_sha256\": \"%s\", \"tape_post_sha256\": \"%s\", "
           "\"tape_bytes\": %zu, \"witness\": \"%s\"}\n",
           mode, n, cnf.m, (unsigned long long)seed,
           cycles_used, winning_ritz_rank, lanczos_iters,
           lam_max, ritz_res,
           raw_seed_u, after_torus_u, verified_u,
           k2_ms, yreg_ms, torus_ms, polish_ms, total_ms,
           ct.restored ? "true" : "false", sha16,
           pre_hex, mid_hex, post_hex,
           (size_t)n * sizeof(uint32_t), wstr);

    if (dump_seed_q15 != NULL) {
        FILE *sfp = fopen(dump_seed_q15, "wb");
        if (sfp) {
            for (int i = 0; i < n; ++i) {
                double v = best_soft[i];
                if (v > 0.999) v = 0.999;
                if (v < -0.999) v = -0.999;
                int16_t q = (int16_t)(v * 32767.0);
                fwrite(&q, sizeof(int16_t), 1, sfp);
            }
            fclose(sfp);
        }
    }
    cat_tape_free(&ct);
    free(wstr); free(best_x); free(soft); free(best_soft); free(cand_x);
    free_cnf3(&cnf);
    return 0;
}
