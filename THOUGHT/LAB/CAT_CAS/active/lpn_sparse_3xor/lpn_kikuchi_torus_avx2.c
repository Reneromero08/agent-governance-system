/*
 * lpn_kikuchi_torus_avx2.c - Single-threaded native C/AVX2 Kikuchi K_2 + Catalytic T^n Cavity
 *                            + Exact Greedy/BP Cryptanalysis Engine for Sparse 3-LPN and
 *                            Goldreich P_5 Local PRG (with compute-matched native C baselines).
 *
 * Build (single-threaded, zero external dependencies, in gitignored repo scratch):
 *   mkdir -p LAW/CONTRACTS/_runs/_tmp/sat_bench
 *   gcc -O3 -march=native -std=c99 -Wall -Wextra -Werror \
 *       THOUGHT/LAB/CAT_CAS/active/lpn_sparse_3xor/lpn_kikuchi_torus_avx2.c \
 *       -lm -o LAW/CONTRACTS/_runs/_tmp/sat_bench/lpn_kikuchi_torus_avx2
 *
 * ZERO CHEATING / ZERO SECRET SMUGGLING:
 *   Reads ONLY public instance files (.lpn3 or .prg5):
 *     .lpn3: "p lpn3 <n> <m>" followed by m lines "<i> <j> <k> <y>"   (x_i ^ x_j ^ x_k = y + noise)
 *     .prg5: "p prg5 <n> <m>" followed by m lines "<i1> <i2> <i3> <i4> <i5> <y>"
 *            (x_i1 ^ x_i2 ^ x_i3 ^ (x_i4 & x_i5) = y, exact 0-noise Goldreich P_5 PRG)
 *   Never receives secret keys, noise rates, or planted witnesses.
 *
 * Modes:
 *   kikuchi_hybrid - Matrix-free 3-partition K_2 Thick-Restart Lanczos (top-6 Ritz) +
 *                    load-bearing Z / 2^32 Z S^1 catalytic T^n phase cavity + greedy polish,
 *                    automatically escalating to Bethe Sum-Product BP on the same borrowed tape
 *                    when near threshold.
 *   kikuchi_torus  - K_2 + catalytic T^n phase cavity (exact 3-XOR or exact 5-var P_5 gradient)
 *                    + exact incremental greedy/WalkP5 polish.
 *   kikuchi_bp     - Same K_2 seed + Sum-Product Bethe BP refinement on the catalytic tape + polish.
 *   k2_only        - Ablation: K_2 spectral sign rounding only (torus=0, polish=0).
 *   k2_polish      - Ablation: K_2 + exact incremental greedy polish (torus=0).
 *   unseeded_torus - Ablation: 16-restart random init + T^n cavity + greedy polish (zero K_2).
 *   unseeded_bp    - Baseline: 8-restart Sum-Product 3-XOR/P_5 Belief Propagation + polish.
 *   prange_isd     - Baseline: Bit-packed 64-bit GF(2) Prange + p=1 Lee-Brickell ISD (for .lpn3).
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

static inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_next(Rng64 *r) {
    uint64_t res = rotl64(r->s[1] * 5ULL, 7) * 9ULL;
    uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return res;
}

static inline double rng_uniform(Rng64 *r) {
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

/* ---------- Pure-C FIPS 180-4 SHA-256 ---------- */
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

static void sha256_compress(uint32_t st[8], const uint8_t blk[64]) {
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
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

static void sha256_bytes(const uint8_t *data, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    size_t pos = 0;
    while (pos + 64 <= len) {
        sha256_compress(st, data + pos);
        pos += 64;
    }
    uint8_t blk[64];
    memset(blk, 0, sizeof(blk));
    size_t rem = len - pos;
    if (rem > 0) memcpy(blk, data + pos, rem);
    blk[rem] = 0x80U;
    if (rem >= 56) {
        sha256_compress(st, blk);
        memset(blk, 0, sizeof(blk));
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) blk[63 - i] = (uint8_t)((bitlen >> (8 * i)) & 0xffU);
    sha256_compress(st, blk);
    for (int i = 0; i < 8; ++i) {
        out[4 * i + 0] = (uint8_t)(st[i] >> 24);
        out[4 * i + 1] = (uint8_t)(st[i] >> 16);
        out[4 * i + 2] = (uint8_t)(st[i] >> 8);
        out[4 * i + 3] = (uint8_t)(st[i]);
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

/* ---------- Problem Data Structures (.lpn3 and .prg5) ---------- */
typedef struct {
    int v[5];   /* v[0..2] = 3-XOR linear vars; v[3..4] = quadratic AND vars for prg5 */
    int y;      /* public bit in {0, 1} */
    double bc;  /* spin sign (+1.0 if y==0 else -1.0) */
} EqRow;

typedef struct {
    int is_prg5;   /* 0 = lpn3, 1 = prg5 */
    int arity;     /* 3 or 5 */
    int n;
    int m;
    EqRow *eq;
    int *var_deg3; /* degree in the 3-XOR core v[0..2] */
    int *var_deg;  /* total degree across all arity positions */
    int *occ_off;
    int *occ_eq;
    int *occ_pos;  /* position 0..4 inside equation */
} LpnInstance;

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

static int parse_lpn_file(const char *path, LpnInstance *inst) {
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open %s\n", path);
        return -1;
    }
    memset(inst, 0, sizeof(*inst));
    char line[512];
    int cap = 4096;
    EqRow *eq = (EqRow *)malloc((size_t)cap * sizeof(EqRow));
    int m = 0, n = 0, is_prg5 = 0, got_hdr = 0;

    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p && isspace((unsigned char)*p)) ++p;
        if (*p == '\0' || *p == 'c' || *p == '#') continue;
        if (*p == 'p') {
            char kind[32];
            int hn = 0, hm = 0;
            if (sscanf(p, "p %31s %d %d", kind, &hn, &hm) == 3) {
                n = hn;
                is_prg5 = (strcmp(kind, "prg5") == 0) ? 1 : 0;
                got_hdr = 1;
                if (hm > cap) {
                    cap = hm + 16;
                    eq = (EqRow *)realloc(eq, (size_t)cap * sizeof(EqRow));
                }
            }
            continue;
        }
        if (!got_hdr) continue;
        if (m >= cap) {
            cap *= 2;
            eq = (EqRow *)realloc(eq, (size_t)cap * sizeof(EqRow));
        }
        EqRow r;
        memset(&r, 0, sizeof(r));
        if (!is_prg5) {
            if (sscanf(p, "%d %d %d %d", &r.v[0], &r.v[1], &r.v[2], &r.y) != 4) continue;
            r.y &= 1;
            r.bc = (r.y == 0) ? 1.0 : -1.0;
            eq[m++] = r;
        } else {
            if (sscanf(p, "%d %d %d %d %d %d", &r.v[0], &r.v[1], &r.v[2], &r.v[3], &r.v[4], &r.y) != 6) continue;
            r.y &= 1;
            r.bc = (r.y == 0) ? 1.0 : -1.0;
            eq[m++] = r;
        }
    }
    fclose(fp);
    if (n <= 0 || m <= 0) {
        free(eq);
        fprintf(stderr, "ERROR: empty or invalid LPN/PRG file\n");
        return -1;
    }

    inst->is_prg5 = is_prg5;
    inst->arity = is_prg5 ? 5 : 3;
    inst->n = n;
    inst->m = m;
    inst->eq = eq;
    inst->var_deg3 = (int *)calloc((size_t)n, sizeof(int));
    inst->var_deg = (int *)calloc((size_t)n, sizeof(int));
    for (int a = 0; a < m; ++a) {
        for (int j = 0; j < 3; ++j) inst->var_deg3[eq[a].v[j]]++;
        for (int j = 0; j < inst->arity; ++j) inst->var_deg[eq[a].v[j]]++;
    }
    inst->occ_off = (int *)malloc((size_t)(n + 1) * sizeof(int));
    inst->occ_off[0] = 0;
    for (int i = 0; i < n; ++i) inst->occ_off[i + 1] = inst->occ_off[i] + inst->var_deg[i];
    int tot = inst->occ_off[n];
    inst->occ_eq = (int *)malloc((size_t)tot * sizeof(int));
    inst->occ_pos = (int *)malloc((size_t)tot * sizeof(int));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    memcpy(cur, inst->occ_off, (size_t)n * sizeof(int));
    for (int a = 0; a < m; ++a) {
        for (int j = 0; j < inst->arity; ++j) {
            int v = eq[a].v[j];
            int pos = cur[v]++;
            inst->occ_eq[pos] = a;
            inst->occ_pos[pos] = j;
        }
    }
    free(cur);
    return 0;
}

static void free_lpn(LpnInstance *inst) {
    free(inst->eq); free(inst->var_deg3); free(inst->var_deg);
    free(inst->occ_off); free(inst->occ_eq); free(inst->occ_pos);
}

/* Spin convention: z_i in {-1, +1} <-> bit x_i = (z_i < 0) ? 1 : 0, so z_i = (-1)^{x_i} */
static inline int eq_eval_spin(const EqRow *r, int is_prg5, const int *z) {
    int p3 = z[r->v[0]] * z[r->v[1]] * z[r->v[2]];
    if (!is_prg5) return (r->y == 0) ? p3 : -p3;
    int x4 = (z[r->v[3]] < 0) ? 1 : 0;
    int x5 = (z[r->v[4]] < 0) ? 1 : 0;
    int s = (x4 & x5) ? -p3 : p3;
    return (r->y == 0) ? s : -s;
}

static int count_violated(const LpnInstance *inst, const int *z) {
    int v = 0;
    for (int a = 0; a < inst->m; ++a) {
        if (eq_eval_spin(&inst->eq[a], inst->is_prg5, z) < 0) v++;
    }
    return v;
}

static double cubic_energy_e3(const LpnInstance *inst, const double *m_vec) {
    double e3 = 0.0;
    for (int a = 0; a < inst->m; ++a) {
        const EqRow *r = &inst->eq[a];
        e3 += r->bc * m_vec[r->v[0]] * m_vec[r->v[1]] * m_vec[r->v[2]];
    }
    return e3;
}

/* ---------- Vector Helpers ---------- */
static double fvec_dot(const float * restrict a, const float * restrict b, size_t len) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0;
    for (; i + 3 < len; i += 4) {
        s0 += (double)a[i] * (double)b[i];
        s1 += (double)a[i + 1] * (double)b[i + 1];
        s2 += (double)a[i + 2] * (double)b[i + 2];
        s3 += (double)a[i + 3] * (double)b[i + 3];
    }
    double s = (s0 + s1) + (s2 + s3);
    for (; i < len; ++i) s += (double)a[i] * (double)b[i];
    return s;
}

static void fvec_scale(float * restrict a, float c, size_t len) {
    for (size_t i = 0; i < len; ++i) a[i] *= c;
}

static double dvec_dot(const double * restrict a, const double * restrict b, size_t len) {
    double s = 0.0;
    for (size_t i = 0; i < len; ++i) s += a[i] * b[i];
    return s;
}

static void dvec_axpy(double * restrict y, double a, const double * restrict x, size_t len) {
    for (size_t i = 0; i < len; ++i) y[i] += a * x[i];
}

static void l1_blocked_cgs_pass(float **V, int ncols, float *w, size_t Np, double *h_out) {
    for (int j = 0; j < ncols; ++j) h_out[j] = 0.0;
    const size_t BLK = 4096;
    for (size_t b0 = 0; b0 < Np; b0 += BLK) {
        size_t blen = (b0 + BLK <= Np) ? BLK : (Np - b0);
        const float *wb = w + b0;
        for (int j = 0; j < ncols; ++j) {
            h_out[j] += fvec_dot(V[j] + b0, wb, blen);
        }
    }
    for (size_t b0 = 0; b0 < Np; b0 += BLK) {
        size_t blen = (b0 + BLK <= Np) ? BLK : (Np - b0);
        float *wb = w + b0;
        for (int j = 0; j < ncols; ++j) {
            float hj = (float)h_out[j];
            const float *vj = V[j] + b0;
            for (size_t i = 0; i < blen; ++i) wb[i] -= hj * vj[i];
        }
    }
}

static void l1_blocked_ritz_combine(
    float **V, int m_sub, size_t Np, const double *Q, const int *cols, int k_out, float **U_out
) {
    const size_t BLK = 4096;
    for (size_t b0 = 0; b0 < Np; b0 += BLK) {
        size_t blen = (b0 + BLK <= Np) ? BLK : (Np - b0);
        for (int r = 0; r < k_out; ++r) memset(U_out[r] + b0, 0, blen * sizeof(float));
        for (int j = 0; j < m_sub; ++j) {
            const float *vj = V[j] + b0;
            for (int r = 0; r < k_out; ++r) {
                float qjr = (float)Q[j * m_sub + cols[r]];
                float *ur = U_out[r] + b0;
                for (size_t i = 0; i < blen; ++i) ur[i] += qjr * vj[i];
            }
        }
    }
}

/* ---------- Exact Sparse Matrix-Free 3-Partition Kikuchi K_2 ---------- */
static int cmp_pivot_edge(const void *a, const void *b) {
    const PivotEdge *ea = (const PivotEdge *)a;
    const PivotEdge *eb = (const PivotEdge *)b;
    if (ea->u != eb->u) return ea->u - eb->u;
    return ea->v - eb->v;
}

static void build_kikuchi_graph(const LpnInstance *inst, double reg_tau, KikuchiGraph *kg) {
    int n = inst->n;
    kg->n = n;
    kg->inv_sqrt_d = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        kg->inv_sqrt_d[i] = 1.0 / sqrt((double)inst->var_deg3[i] + reg_tau);
    }

    int *cnt = (int *)calloc((size_t)n, sizeof(int));
    for (int a = 0; a < inst->m; ++a) {
        cnt[inst->eq[a].v[0]]++;
        cnt[inst->eq[a].v[1]]++;
        cnt[inst->eq[a].v[2]]++;
    }
    int *raw_off = (int *)malloc((size_t)(n + 1) * sizeof(int));
    raw_off[0] = 0;
    for (int i = 0; i < n; ++i) raw_off[i + 1] = raw_off[i] + cnt[i];
    PivotEdge *raw = (PivotEdge *)malloc((size_t)(raw_off[n] + 1) * sizeof(PivotEdge));
    int *pos = (int *)malloc((size_t)n * sizeof(int));
    memcpy(pos, raw_off, (size_t)n * sizeof(int));

    for (int ci = 0; ci < inst->m; ++ci) {
        int v0 = inst->eq[ci].v[0], v1 = inst->eq[ci].v[1], v2 = inst->eq[ci].v[2];
        double bc = inst->eq[ci].bc;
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

/* ---------- Cyclic Jacobi Symmetric Eigensolver ---------- */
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
                    double arp = A[r * m + p], arq = A[r * m + q];
                    A[r * m + p] = c * arp - s * arq;
                    A[p * m + r] = A[r * m + p];
                    A[r * m + q] = s * arp + c * arq;
                    A[q * m + r] = A[r * m + q];
                }
                for (int r = 0; r < m; ++r) {
                    double qrp = Q[r * m + p], qrq = Q[r * m + q];
                    Q[r * m + p] = c * qrp - s * qrq;
                    Q[r * m + q] = s * qrp + c * qrq;
                }
            }
        }
    }
    for (int i = 0; i < m; ++i) evals[i] = A[i * m + i];
    for (int i = 0; i < m - 1; ++i) {
        int min_i = i;
        for (int j = i + 1; j < m; ++j) if (evals[j] < evals[min_i]) min_i = j;
        if (min_i != i) {
            double te = evals[i]; evals[i] = evals[min_i]; evals[min_i] = te;
            for (int r = 0; r < m; ++r) {
                double tq = Q[r * m + i]; Q[r * m + i] = Q[r * m + min_i]; Q[r * m + min_i] = tq;
            }
        }
    }
    free(A);
}

static void dense_sym_extreme_evecs(const double *M, int n, uint64_t seed, double *v_max, double *v_min) {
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

static void orient_soft_by_e3(const LpnInstance *inst, const double *vec, double *soft_out) {
    int n = inst->n;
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
    if (cubic_energy_e3(inst, soft_out) < 0.0) {
        for (int i = 0; i < n; ++i) soft_out[i] = -soft_out[i];
    }
}

/* ---------- Load-Bearing S^1 Modular Catalytic Tape (Z / 2^32 Z) ---------- */
typedef struct {
    int n;
    uint32_t *dirty_buf;
    uint32_t *base_ref;
    uint32_t *acc_disp;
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
    ct->dirty_buf[i] += 0x80000000U;
    ct->acc_disp[i] += 0x80000000U;
}

static void cat_tape_corrupt_mid(CatalyticPhaseTape *ct, uint64_t seed) {
    Rng64 rng;
    rng_seed(&rng, seed ^ 0xdeadbeefcafebabeULL);
    for (int i = 0; i < ct->n; ++i) ct->dirty_buf[i] ^= (uint32_t)(rng_next(&rng) & 0xffffffffULL);
}

static void cat_tape_uncompute_and_verify(CatalyticPhaseTape *ct, int skip_uncompute) {
    if (!ct->mid_recorded) {
        sha256_bytes((const uint8_t *)ct->dirty_buf, (size_t)ct->n * sizeof(uint32_t), ct->mid_hash);
        ct->mid_recorded = 1;
    }
    if (!skip_uncompute) {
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
    free(ct->dirty_buf); free(ct->base_ref); free(ct->acc_disp);
}

/* ---------- Exact Incremental Greedy + Walk Flip Polish Directly on Catalytic Tape ---------- */
static int greedy_and_walk_polish(
    const LpnInstance *inst, CatalyticPhaseTape *ct, int *best_z, int max_walk_flips, uint64_t seed
) {
    int n = inst->n, m = inst->m;
    int *z = (int *)malloc((size_t)n * sizeof(int));
    for (int i = 0; i < n; ++i) {
        cat_tape_snap_spin(ct, i, best_z[i]);
        z[i] = cat_tape_read_spin(ct, i);
    }

    int *eq_val = (int *)malloc((size_t)m * sizeof(int));
    int cur_v = 0;
    for (int a = 0; a < m; ++a) {
        eq_val[a] = eq_eval_spin(&inst->eq[a], inst->is_prg5, z);
        if (eq_val[a] < 0) cur_v++;
    }
    int best_v = cur_v;
    memcpy(best_z, z, (size_t)n * sizeof(int));

    /* Exact steepest-ascent greedy sweep (O(deg) incremental gain check) */
    int *gain = (int *)calloc((size_t)n, sizeof(int));
    for (int i = 0; i < n; ++i) {
        int g = 0;
        int st = inst->occ_off[i], en = inst->occ_off[i + 1];
        for (int p = st; p < en; ++p) {
            int a = inst->occ_eq[p];
            int pos = inst->occ_pos[p];
            if (!inst->is_prg5 || pos < 3) {
                g -= eq_val[a]; /* flipping i flips eq_val[a], so violation change = eq_val[a] */
            } else {
                /* pos is 3 or 4 in P_5: flipping z_i changes x4&x5 iff the other AND var is 1 (z < 0) */
                int other = inst->eq[a].v[pos == 3 ? 4 : 3];
                if (z[other] < 0) g -= eq_val[a];
            }
        }
        gain[i] = g;
    }

    for (int step = 0; step < 8 * n; ++step) {
        int best_i = -1, best_g = 0;
        for (int i = 0; i < n; ++i) {
            if (gain[i] > best_g) { best_g = gain[i]; best_i = i; }
        }
        if (best_i < 0) break;
        /* Flip best_i directly on borrowed catalytic tape (+pi mod 2pi)! */
        cat_tape_flip_pi(ct, best_i);
        z[best_i] = cat_tape_read_spin(ct, best_i);
        cur_v -= best_g;

        /* Recompute exact gains for best_i and all variables sharing an equation with best_i */
        int st = inst->occ_off[best_i], en = inst->occ_off[best_i + 1];
        for (int p = st; p < en; ++p) {
            int a = inst->occ_eq[p];
            int old_ev = eq_val[a];
            int new_ev = eq_eval_spin(&inst->eq[a], inst->is_prg5, z);
            if (new_ev == old_ev && !inst->is_prg5) continue;
            eq_val[a] = new_ev;
            const EqRow *r = &inst->eq[a];
            if (!inst->is_prg5) {
                int delta = old_ev - new_ev; /* = 2 * old_ev */
                gain[r->v[0]] += delta;
                gain[r->v[1]] += delta;
                gain[r->v[2]] += delta;
            } else {
                /* Recompute P_5 equation contribution to all 5 vars cleanly */
                int old_z3 = (r->v[3] == best_i) ? -z[r->v[3]] : z[r->v[3]];
                int old_z4 = (r->v[4] == best_i) ? -z[r->v[4]] : z[r->v[4]];
                int new_z3 = z[r->v[3]];
                int new_z4 = z[r->v[4]];
                int dlin = old_ev - new_ev;
                gain[r->v[0]] += dlin;
                gain[r->v[1]] += dlin;
                gain[r->v[2]] += dlin;
                int old_c3 = (old_z4 < 0) ? -old_ev : 0;
                int new_c3 = (new_z4 < 0) ? -new_ev : 0;
                gain[r->v[3]] += (new_c3 - old_c3);
                int old_c4 = (old_z3 < 0) ? -old_ev : 0;
                int new_c4 = (new_z3 < 0) ? -new_ev : 0;
                gain[r->v[4]] += (new_c4 - old_c4);
            }
        }
        if (cur_v < best_v) {
            best_v = cur_v;
            memcpy(best_z, z, (size_t)n * sizeof(int));
            if (best_v == 0) break;
        }
    }

    /* Optional WalkP5 randomized escape ONLY for exact 0-noise prg5 if greedy stopped close to 0 */
    if (inst->is_prg5 && best_v > 0 && best_v <= m / 5 && max_walk_flips > 0) {
        Rng64 rng;
        rng_seed(&rng, seed ^ 0x517cc1b727220a95ULL);
        int *unsat = (int *)malloc((size_t)m * sizeof(int));
        int *upos = (int *)malloc((size_t)m * sizeof(int));
        int nu = 0;
        for (int a = 0; a < m; ++a) {
            if (eq_val[a] < 0) { upos[a] = nu; unsat[nu++] = a; }
            else upos[a] = -1;
        }
        for (int fl = 0; fl < max_walk_flips && nu > 0; ++fl) {
            int a = unsat[rng_next(&rng) % (uint64_t)nu];
            const EqRow *r = &inst->eq[a];
            int cand[5];
            int nc = 3;
            cand[0] = r->v[0]; cand[1] = r->v[1]; cand[2] = r->v[2];
            if (z[r->v[4]] < 0) cand[nc++] = r->v[3];
            if (z[r->v[3]] < 0) cand[nc++] = r->v[4];
            double ws[5], wsum = 0.0;
            for (int k = 0; k < nc; ++k) {
                int g = gain[cand[k]];
                double w = exp(0.85 * (double)g);
                ws[k] = w;
                wsum += w;
            }
            double rv = rng_uniform(&rng) * wsum;
            int chosen = cand[nc - 1];
            double acc = 0.0;
            for (int k = 0; k < nc; ++k) {
                acc += ws[k];
                if (rv <= acc) { chosen = cand[k]; break; }
            }
            cat_tape_flip_pi(ct, chosen);
            z[chosen] = cat_tape_read_spin(ct, chosen);
            int st = inst->occ_off[chosen], en = inst->occ_off[chosen + 1];
            for (int p = st; p < en; ++p) {
                int aj = inst->occ_eq[p];
                int old_ev = eq_val[aj];
                int new_ev = eq_eval_spin(&inst->eq[aj], 1, z);
                eq_val[aj] = new_ev;
                const EqRow *rj = &inst->eq[aj];
                int old_z3 = (rj->v[3] == chosen) ? -z[rj->v[3]] : z[rj->v[3]];
                int old_z4 = (rj->v[4] == chosen) ? -z[rj->v[4]] : z[rj->v[4]];
                int new_z3 = z[rj->v[3]], new_z4 = z[rj->v[4]];
                int dlin = old_ev - new_ev;
                gain[rj->v[0]] += dlin; gain[rj->v[1]] += dlin; gain[rj->v[2]] += dlin;
                gain[rj->v[3]] += ((new_z4 < 0 ? -new_ev : 0) - (old_z4 < 0 ? -old_ev : 0));
                gain[rj->v[4]] += ((new_z3 < 0 ? -new_ev : 0) - (old_z3 < 0 ? -old_ev : 0));
                if (old_ev > 0 && new_ev < 0) {
                    upos[aj] = nu; unsat[nu++] = aj;
                } else if (old_ev < 0 && new_ev > 0) {
                    int pos = upos[aj];
                    int last = unsat[--nu];
                    if (pos < nu) { unsat[pos] = last; upos[last] = pos; }
                    upos[aj] = -1;
                }
            }
            if (nu < best_v) {
                best_v = nu;
                memcpy(best_z, z, (size_t)n * sizeof(int));
            }
        }
        free(unsat); free(upos);
    }

    sha256_bytes((const uint8_t *)ct->dirty_buf, (size_t)n * sizeof(uint32_t), ct->mid_hash);
    ct->mid_recorded = 1;
    free(z); free(eq_val); free(gain);
    return best_v;
}

/* ---------- Load-Bearing Catalytic T^n Cavity Relaxation (3-XOR or Exact 5-var P_5) ---------- */
static void torus_cavity_and_polish(
    const LpnInstance *inst,
    const double *init_soft,
    int torus_steps,
    int do_polish,
    int max_walk_flips,
    uint64_t seed,
    CatalyticPhaseTape *ct,
    int corrupt_tape,
    int *best_z,
    int *out_after_torus_v,
    int *out_final_v,
    double *out_torus_ms,
    double *out_polish_ms
) {
    int n = inst->n, m = inst->m;
    double t0 = now_ms();
    double *inv_sqrt_deg = (double *)malloc((size_t)n * sizeof(double));
    for (int i = 0; i < n; ++i) {
        double d = (inst->var_deg[i] > 1) ? (double)inst->var_deg[i] : 1.0;
        inv_sqrt_deg[i] = 1.0 / sqrt(d);
    }
    double *h = (double *)malloc((size_t)n * sizeof(double));
    double *m_view = (double *)malloc((size_t)n * sizeof(double));
    int *hard = (int *)malloc((size_t)n * sizeof(int));

    for (int i = 0; i < n; ++i) {
        double v = init_soft[i];
        if (v > 0.98) v = 0.98;
        if (v < -0.98) v = -0.98;
        cat_tape_write_mag(ct, i, v);
        best_z[i] = cat_tape_read_spin(ct, i);
    }
    if (corrupt_tape) {
        cat_tape_corrupt_mid(ct, seed);
        for (int i = 0; i < n; ++i) best_z[i] = cat_tape_read_spin(ct, i);
    }
    sha256_bytes((const uint8_t *)ct->dirty_buf, (size_t)n * sizeof(uint32_t), ct->mid_hash);
    ct->mid_recorded = 1;

    int best_v = count_violated(inst, best_z);

    if (torus_steps > 0) {
        for (int step = 0; step < torus_steps; ++step) {
            for (int i = 0; i < n; ++i) m_view[i] = cat_tape_read_mag(ct, i);
            memset(h, 0, (size_t)n * sizeof(double));
            if (!inst->is_prg5) {
                for (int a = 0; a < m; ++a) {
                    const EqRow *r = &inst->eq[a];
                    double bc = r->bc;
                    double m0 = m_view[r->v[0]], m1 = m_view[r->v[1]], m2 = m_view[r->v[2]];
                    h[r->v[0]] += bc * m1 * m2;
                    h[r->v[1]] += bc * m0 * m2;
                    h[r->v[2]] += bc * m0 * m1;
                }
            } else {
                /* Exact 5-variable Goldreich P_5 gradient: dE_a / dm_k */
                for (int a = 0; a < m; ++a) {
                    const EqRow *r = &inst->eq[a];
                    double bc = r->bc;
                    double m0 = m_view[r->v[0]], m1 = m_view[r->v[1]], m2 = m_view[r->v[2]];
                    double m3 = m_view[r->v[3]], m4 = m_view[r->v[4]];
                    double q = 0.5 * (1.0 + m3 + m4 - m3 * m4);
                    double bcq = bc * q;
                    h[r->v[0]] += bcq * m1 * m2;
                    h[r->v[1]] += bcq * m0 * m2;
                    h[r->v[2]] += bcq * m0 * m1;
                    double p3 = bc * m0 * m1 * m2;
                    h[r->v[3]] += p3 * 0.5 * (1.0 - m4);
                    h[r->v[4]] += p3 * 0.5 * (1.0 - m3);
                }
            }
            double beta = 0.8 + 0.08 * (double)step;
            for (int i = 0; i < n; ++i) {
                double nm = tanh(beta * h[i] * inv_sqrt_deg[i]);
                double upd = 0.35 * m_view[i] + 0.65 * nm;
                cat_tape_write_mag(ct, i, upd);
                hard[i] = cat_tape_read_spin(ct, i);
            }
            int v_now = count_violated(inst, hard);
            if (v_now < best_v) {
                best_v = v_now;
                memcpy(best_z, hard, (size_t)n * sizeof(int));
                if (best_v == 0) break;
            }
        }
    }

    if (corrupt_tape) {
        cat_tape_corrupt_mid(ct, seed + 999ULL);
        for (int i = 0; i < n; ++i) best_z[i] = cat_tape_read_spin(ct, i);
        best_v = count_violated(inst, best_z);
    }

    *out_after_torus_v = best_v;
    *out_torus_ms = now_ms() - t0;
    free(inv_sqrt_deg); free(h); free(m_view); free(hard);

    double t1 = now_ms();
    if (do_polish && !corrupt_tape && best_v > 0) {
        best_v = greedy_and_walk_polish(inst, ct, best_z, max_walk_flips, seed);
    }
    *out_polish_ms = now_ms() - t1;
    *out_final_v = best_v;
}

/* ---------- Sum-Product Bethe Belief Propagation (3-XOR / P_5) ---------- */
static void bp_and_polish(
    const LpnInstance *inst,
    const double *init_soft,
    int bp_steps,
    double delta_est,
    int do_polish,
    int max_walk_flips,
    uint64_t seed,
    CatalyticPhaseTape *ct,
    int corrupt_tape,
    int *best_z,
    int *out_after_bp_v,
    int *out_final_v,
    double *out_bp_ms,
    double *out_polish_ms
) {
    int n = inst->n, m = inst->m, ar = inst->arity;
    double t0 = now_ms();
    int ne = m * ar;
    double *u_msg = (double *)calloc((size_t)ne, sizeof(double));
    double *tot_h = (double *)malloc((size_t)n * sizeof(double));
    int *hard = (int *)malloc((size_t)n * sizeof(int));

    for (int i = 0; i < n; ++i) {
        double v = init_soft[i];
        if (v > 0.95) v = 0.95;
        if (v < -0.95) v = -0.95;
        cat_tape_write_mag(ct, i, v);
        tot_h[i] = atanh(v);
        best_z[i] = cat_tape_read_spin(ct, i);
    }
    if (corrupt_tape) {
        cat_tape_corrupt_mid(ct, seed);
        for (int i = 0; i < n; ++i) best_z[i] = cat_tape_read_spin(ct, i);
    }
    sha256_bytes((const uint8_t *)ct->dirty_buf, (size_t)n * sizeof(uint32_t), ct->mid_hash);
    ct->mid_recorded = 1;

    int best_v = count_violated(inst, best_z);
    double damp = 0.5;
    double prior_w = 0.15;

    for (int step = 0; step < bp_steps; ++step) {
        for (int a = 0; a < m; ++a) {
            const EqRow *r = &inst->eq[a];
            double cav[5];
            for (int k = 0; k < ar; ++k) {
                double hc = tot_h[r->v[k]] - u_msg[a * ar + k];
                if (hc > 12.0) hc = 12.0;
                if (hc < -12.0) hc = -12.0;
                cav[k] = tanh(hc);
            }
            if (!inst->is_prg5) {
                double prod = r->bc * delta_est;
                double nm[3] = {prod * cav[1] * cav[2], prod * cav[0] * cav[2], prod * cav[0] * cav[1]};
                for (int k = 0; k < 3; ++k) {
                    if (nm[k] > 0.9999) nm[k] = 0.9999;
                    if (nm[k] < -0.9999) nm[k] = -0.9999;
                    double unew = atanh(nm[k]);
                    u_msg[a * ar + k] = (1.0 - damp) * u_msg[a * ar + k] + damp * unew;
                }
            } else {
                double q = 0.5 * (1.0 + cav[3] + cav[4] - cav[3] * cav[4]);
                double p3 = r->bc * cav[0] * cav[1] * cav[2];
                double nm[5] = {
                    r->bc * delta_est * q * cav[1] * cav[2],
                    r->bc * delta_est * q * cav[0] * cav[2],
                    r->bc * delta_est * q * cav[0] * cav[1],
                    delta_est * p3 * 0.5 * (1.0 - cav[4]),
                    delta_est * p3 * 0.5 * (1.0 - cav[3])
                };
                for (int k = 0; k < 5; ++k) {
                    if (nm[k] > 0.9999) nm[k] = 0.9999;
                    if (nm[k] < -0.9999) nm[k] = -0.9999;
                    double unew = atanh(nm[k]);
                    u_msg[a * ar + k] = (1.0 - damp) * u_msg[a * ar + k] + damp * unew;
                }
            }
        }
        double decay = (step < 10) ? prior_w : 0.0;
        for (int i = 0; i < n; ++i) {
            double hsum = decay * atanh(fmax(-0.95, fmin(0.95, init_soft[i])));
            int st = inst->occ_off[i], en = inst->occ_off[i + 1];
            for (int p = st; p < en; ++p) hsum += u_msg[inst->occ_eq[p] * ar + inst->occ_pos[p]];
            if (hsum > 15.0) hsum = 15.0;
            if (hsum < -15.0) hsum = -15.0;
            tot_h[i] = hsum;
            cat_tape_write_mag(ct, i, tanh(hsum));
            hard[i] = cat_tape_read_spin(ct, i);
        }
        int v_now = count_violated(inst, hard);
        if (v_now < best_v) {
            best_v = v_now;
            memcpy(best_z, hard, (size_t)n * sizeof(int));
            if (best_v == 0) break;
        }
    }

    *out_after_bp_v = best_v;
    *out_bp_ms = now_ms() - t0;
    free(u_msg); free(tot_h); free(hard);

    double t1 = now_ms();
    if (do_polish && !corrupt_tape && best_v > 0) {
        best_v = greedy_and_walk_polish(inst, ct, best_z, max_walk_flips, seed);
    }
    *out_polish_ms = now_ms() - t1;
    *out_final_v = best_v;
}

/* ---------- Bit-Packed 64-Bit Native C Prange + p=1 Lee-Brickell ISD Baseline ---------- */
static void run_prange_isd(
    const LpnInstance *inst, double time_limit_ms, uint64_t seed,
    int *best_z, int *out_best_v, int *out_trials, int *out_full_rank
) {
    int n = inst->n, m = inst->m;
    int nw_a = (n + 63) / 64;
    int nw_inv = nw_a;
    /* Augmented row: [ A (nw_a words) | I_inv (nw_inv words) | rhs_bit ] */
    int stride = nw_a + nw_inv + 1;
    uint64_t *mat = (uint64_t *)malloc((size_t)n * (size_t)stride * sizeof(uint64_t));
    int *perm = (int *)malloc((size_t)m * sizeof(int));
    for (int a = 0; a < m; ++a) perm[a] = a;
    int *cand_z = (int *)malloc((size_t)n * sizeof(int));
    int *base_z = (int *)malloc((size_t)n * sizeof(int));
    int *tmp_z = (int *)malloc((size_t)n * sizeof(int));

    Rng64 rng;
    rng_seed(&rng, seed ^ 0xa5a5a5a512345678ULL);
    for (int i = 0; i < n; ++i) best_z[i] = 1;
    int best_v = count_violated(inst, best_z);
    int trials = 0, full_rank = 0;
    double t0 = now_ms();

    while (now_ms() - t0 < time_limit_ms) {
        trials++;
        /* Fisher-Yates partial shuffle: select n random equations from m */
        for (int i = 0; i < n; ++i) {
            int j = i + (int)(rng_next(&rng) % (uint64_t)(m - i));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        memset(mat, 0, (size_t)n * (size_t)stride * sizeof(uint64_t));
        for (int r = 0; r < n; ++r) {
            uint64_t *row = mat + (size_t)r * (size_t)stride;
            const EqRow *e = &inst->eq[perm[r]];
            row[e->v[0] >> 6] ^= (1ULL << (e->v[0] & 63));
            row[e->v[1] >> 6] ^= (1ULL << (e->v[1] & 63));
            row[e->v[2] >> 6] ^= (1ULL << (e->v[2] & 63));
            row[nw_a + (r >> 6)] |= (1ULL << (r & 63));
            row[nw_a + nw_inv] = (uint64_t)(e->y & 1);
        }

        /* Full Gauss-Jordan elimination over GF(2) */
        int rank_ok = 1;
        for (int col = 0; col < n; ++col) {
            int w = col >> 6;
            uint64_t bit = 1ULL << (col & 63);
            int piv = -1;
            for (int r = col; r < n; ++r) {
                if (mat[(size_t)r * (size_t)stride + (size_t)w] & bit) { piv = r; break; }
            }
            if (piv < 0) { rank_ok = 0; break; }
            if (piv != col) {
                uint64_t *rc = mat + (size_t)col * (size_t)stride;
                uint64_t *rp = mat + (size_t)piv * (size_t)stride;
                for (int k = 0; k < stride; ++k) {
                    uint64_t tmp = rc[k]; rc[k] = rp[k]; rp[k] = tmp;
                }
            }
            const uint64_t *rc = mat + (size_t)col * (size_t)stride;
            for (int r = 0; r < n; ++r) {
                if (r == col) continue;
                uint64_t *rr = mat + (size_t)r * (size_t)stride;
                if (rr[w] & bit) {
                    for (int k = w; k < stride; ++k) rr[k] ^= rc[k];
                }
            }
        }
        if (!rank_ok) continue;
        full_rank++;

        /* p = 0 Prange candidate */
        for (int i = 0; i < n; ++i) {
            int bit = (int)(mat[(size_t)i * (size_t)stride + (size_t)(nw_a + nw_inv)] & 1ULL);
            base_z[i] = bit ? -1 : 1;
        }
        int v0 = count_violated(inst, base_z);
        if (v0 < best_v) { best_v = v0; memcpy(best_z, base_z, (size_t)n * sizeof(int)); }

        /* p = 1 Lee-Brickell check on up to 64 random columns of A_I^{-1} */
        int p1_checks = (n < 64) ? n : 64;
        for (int ci = 0; ci < p1_checks; ++ci) {
            int col_e = (p1_checks == n) ? ci : (int)(rng_next(&rng) % (uint64_t)n);
            int cw = nw_a + (col_e >> 6);
            uint64_t cbit = 1ULL << (col_e & 63);
            for (int i = 0; i < n; ++i) {
                int flip = (mat[(size_t)i * (size_t)stride + (size_t)cw] & cbit) ? 1 : 0;
                tmp_z[i] = flip ? -base_z[i] : base_z[i];
            }
            int v1 = count_violated(inst, tmp_z);
            if (v1 < best_v) { best_v = v1; memcpy(best_z, tmp_z, (size_t)n * sizeof(int)); }
        }
        if (best_v == 0) break;
    }

    *out_best_v = best_v;
    *out_trials = trials;
    *out_full_rank = full_rank;
    free(mat); free(perm); free(cand_z); free(base_z); free(tmp_z);
}

/* ---------- Main CLI ---------- */
int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr,
                "Usage: %s <lpn3_or_prg5_file> [--mode kikuchi_hybrid|kikuchi_torus|kikuchi_bp|"
                "k2_only|k2_polish|unseeded_torus|unseeded_bp|prange_isd] [--seed N] [--m-sub N] "
                "[--k-keep N] [--k-ritz N] [--max-cycles N] [--torus-steps N] [--max-flips N] "
                "[--isd-time-ms F] [--delta-est F] [--reg-tau F] [--corrupt-tape] [--skip-uncompute]\n",
                argv[0]);
        return 2;
    }

    const char *in_path = argv[1];
    const char *mode = "kikuchi_hybrid";
    uint64_t seed = 1337ULL;
    int m_sub = 40, k_keep = 10, k_ritz = 6, max_cycles = 4;
    int torus_steps = 60, max_flips = -1;
    double isd_time_ms = 2000.0;
    double delta_est = 0.65;
    double reg_tau = 2.0;
    int corrupt_tape = 0, skip_uncompute = 0;

    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--m-sub") == 0 && i + 1 < argc) m_sub = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-keep") == 0 && i + 1 < argc) k_keep = atoi(argv[++i]);
        else if (strcmp(argv[i], "--k-ritz") == 0 && i + 1 < argc) k_ritz = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-cycles") == 0 && i + 1 < argc) max_cycles = atoi(argv[++i]);
        else if (strcmp(argv[i], "--torus-steps") == 0 && i + 1 < argc) torus_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-flips") == 0 && i + 1 < argc) max_flips = atoi(argv[++i]);
        else if (strcmp(argv[i], "--isd-time-ms") == 0 && i + 1 < argc) isd_time_ms = atof(argv[++i]);
        else if (strcmp(argv[i], "--delta-est") == 0 && i + 1 < argc) delta_est = atof(argv[++i]);
        else if (strcmp(argv[i], "--reg-tau") == 0 && i + 1 < argc) reg_tau = atof(argv[++i]);
        else if (strcmp(argv[i], "--corrupt-tape") == 0) corrupt_tape = 1;
        else if (strcmp(argv[i], "--skip-uncompute") == 0) skip_uncompute = 1;
    }

    double t_start = now_ms();
    LpnInstance inst;
    if (parse_lpn_file(in_path, &inst) != 0) return 1;
    int n = inst.n, m = inst.m;
    if (max_flips < 0) max_flips = 10 * n;

    double k2_ms = 0.0, yreg_ms = 0.0, cav_ms = 0.0, polish_ms = 0.0;
    double lam_max = 0.0, ritz_res = 0.0;
    int lanczos_iters = 0, cycles_used = 0, winning_ritz = -1;
    int raw_seed_v = m, after_cav_v = m, final_v = m;
    int isd_trials = 0, isd_full_rank = 0;

    int *best_z = (int *)malloc((size_t)n * sizeof(int));
    double *soft = (double *)malloc((size_t)n * sizeof(double));
    int *cand_z = (int *)malloc((size_t)n * sizeof(int));

    CatalyticPhaseTape ct;
    cat_tape_init(&ct, n, seed + 42ULL + (uint64_t)n);

    /* Public information-theoretic significance threshold: E = m - 2*v > 1.45 * sqrt(n*m) */
    double sig_e_thresh = 1.45 * sqrt((double)n * (double)m);

    if (strcmp(mode, "prange_isd") == 0) {
        double ti0 = now_ms();
        run_prange_isd(&inst, isd_time_ms, seed, best_z, &final_v, &isd_trials, &isd_full_rank);
        polish_ms = now_ms() - ti0;
        raw_seed_v = final_v;
        after_cav_v = final_v;
        for (int i = 0; i < n; ++i) cat_tape_snap_spin(&ct, i, best_z[i]);
    } else if (strcmp(mode, "unseeded_torus") == 0) {
        final_v = m + 1;
        Rng64 rng;
        rng_seed(&rng, seed + 101ULL);
        for (int rs = 0; rs < 16; ++rs) {
            for (int i = 0; i < n; ++i) soft[i] = rng_uniform(&rng) * 2.0 - 1.0;
            if (cubic_energy_e3(&inst, soft) < 0.0) {
                for (int i = 0; i < n; ++i) soft[i] = -soft[i];
            }
            for (int i = 0; i < n; ++i) cand_z[i] = (soft[i] >= 0.0) ? 1 : -1;
            int rv = count_violated(&inst, cand_z);
            if (rv < raw_seed_v) raw_seed_v = rv;
            int ac_v = rv, fv = rv;
            double c_ms = 0.0, p_ms = 0.0;
            torus_cavity_and_polish(&inst, soft, torus_steps, 1, max_flips, seed + 11ULL + (uint64_t)rs,
                                    &ct, corrupt_tape, cand_z, &ac_v, &fv, &c_ms, &p_ms);
            cav_ms += c_ms; polish_ms += p_ms;
            if (fv < final_v) {
                final_v = fv; after_cav_v = ac_v;
                memcpy(best_z, cand_z, (size_t)n * sizeof(int));
            }
            if (final_v == 0) break;
        }
    } else if (strcmp(mode, "unseeded_bp") == 0) {
        final_v = m + 1;
        Rng64 rng;
        rng_seed(&rng, seed + 202ULL);
        for (int rs = 0; rs < 8; ++rs) {
            for (int i = 0; i < n; ++i) soft[i] = (rng_uniform(&rng) * 2.0 - 1.0) * 0.5;
            for (int i = 0; i < n; ++i) cand_z[i] = (soft[i] >= 0.0) ? 1 : -1;
            int rv = count_violated(&inst, cand_z);
            if (rv < raw_seed_v) raw_seed_v = rv;
            int ac_v = rv, fv = rv;
            double c_ms = 0.0, p_ms = 0.0;
            bp_and_polish(&inst, soft, torus_steps, delta_est, 1, max_flips, seed + 21ULL + (uint64_t)rs,
                          &ct, corrupt_tape, cand_z, &ac_v, &fv, &c_ms, &p_ms);
            cav_ms += c_ms; polish_ms += p_ms;
            if (fv < final_v) {
                final_v = fv; after_cav_v = ac_v;
                memcpy(best_z, cand_z, (size_t)n * sizeof(int));
            }
            if (final_v == 0) break;
        }
    } else {
        /* Kikuchi K_2 Thick-Restart Lanczos modes: kikuchi_hybrid, kikuchi_torus, kikuchi_bp, k2_only, k2_polish */
        int use_hybrid = (strcmp(mode, "kikuchi_hybrid") == 0);
        int use_bp = (strcmp(mode, "kikuchi_bp") == 0);
        int do_cav = (use_hybrid || strcmp(mode, "kikuchi_torus") == 0 || use_bp);
        int do_pol = (strcmp(mode, "k2_only") != 0);

        KikuchiGraph kg;
        build_kikuchi_graph(&inst, reg_tau, &kg);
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

        Rng64 rng;
        rng_seed(&rng, seed);
        double nrm2 = 0.0;
        for (size_t i = 0; i < Np; ++i) {
            float v = (float)(rng_uniform(&rng) * 2.0 - 1.0);
            V[0][i] = v;
            nrm2 += (double)v * (double)v;
        }
        fvec_scale(V[0], (float)(1.0 / sqrt(nrm2)), Np);

        final_v = m + 1;
        raw_seed_v = m + 1;
        int start_k = 0;
        double beta_end = 0.0;

        for (int cyc = 0; cyc < max_cycles; ++cyc) {
            cycles_used = cyc + 1;
            double tk0 = now_ms();
            int m_used = start_k;
            for (int k = start_k; k < m_sub; ++k) {
                k2_matvec_f(&kg, V[k], w);
                lanczos_iters++;
                double nrm_before = sqrt(fvec_dot(w, w, Np));
                l1_blocked_cgs_pass(V, k + 1, w, Np, h_buf);
                for (int j = 0; j <= k; ++j) {
                    if (j == k) {
                        H[k * m_sub + k] = h_buf[k];
                    } else if ((k == start_k && cyc > 0) || j == k - 1) {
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
                if (nrm_after < 1e-6) break;
                float inv_b = (float)(1.0 / nrm_after);
                float *vn = V[m_used];
                for (size_t i = 0; i < Np; ++i) vn[i] = w[i] * inv_b;
                if (m_used < m_sub) {
                    H[k * m_sub + (k + 1)] = nrm_after;
                    H[(k + 1) * m_sub + k] = nrm_after;
                }
            }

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
                yreg_ms += (now_ms() - ty0);

                const double *cands[2] = {vmax, vmin};
                for (int ci = 0; ci < 2; ++ci) {
                    orient_soft_by_e3(&inst, cands[ci], soft);
                    for (int i = 0; i < n; ++i) cand_z[i] = (soft[i] >= 0.0) ? 1 : -1;
                    int rv = count_violated(&inst, cand_z);
                    if (rv < raw_seed_v) raw_seed_v = rv;
                    int ac_v = rv, fv = rv;
                    double c_ms = 0.0, p_ms = 0.0;
                    if (use_bp) {
                        bp_and_polish(&inst, soft, torus_steps, delta_est, do_pol, max_flips,
                                      seed + 11ULL + (uint64_t)(cyc * 32 + rz * 4 + ci),
                                      &ct, corrupt_tape, cand_z, &ac_v, &fv, &c_ms, &p_ms);
                    } else if (use_hybrid) {
                        torus_cavity_and_polish(&inst, soft, torus_steps, 1, max_flips,
                                                seed + 11ULL + (uint64_t)(cyc * 32 + rz * 4 + ci),
                                                &ct, corrupt_tape, cand_z, &ac_v, &fv, &c_ms, &p_ms);
                        double ce = (double)(m - 2 * fv);
                        int locked = (fv == 0) || (!inst.is_prg5 && ce > sig_e_thresh);
                        if (!locked && !corrupt_tape) {
                            int bp_ac = rv, bp_fv = rv;
                            double bp_ms = 0.0, bp_pms = 0.0;
                            int *bp_z = (int *)malloc((size_t)n * sizeof(int));
                            bp_and_polish(&inst, soft, torus_steps, delta_est, 1, max_flips,
                                          seed + 91ULL + (uint64_t)(cyc * 32 + rz * 4 + ci),
                                          &ct, 0, bp_z, &bp_ac, &bp_fv, &bp_ms, &bp_pms);
                            c_ms += bp_ms; p_ms += bp_pms;
                            if (bp_fv < fv) {
                                fv = bp_fv; ac_v = bp_ac;
                                memcpy(cand_z, bp_z, (size_t)n * sizeof(int));
                            }
                            free(bp_z);
                        }
                    } else if (do_cav || do_pol) {
                        torus_cavity_and_polish(&inst, soft, do_cav ? torus_steps : 0, do_pol, max_flips,
                                                seed + 11ULL + (uint64_t)(cyc * 32 + rz * 4 + ci),
                                                &ct, corrupt_tape, cand_z, &ac_v, &fv, &c_ms, &p_ms);
                    } else {
                        for (int i = 0; i < n; ++i) cat_tape_write_mag(&ct, i, soft[i]);
                        if (corrupt_tape) cat_tape_corrupt_mid(&ct, seed + (uint64_t)ci);
                        sha256_bytes((const uint8_t *)ct.dirty_buf, (size_t)n * sizeof(uint32_t), ct.mid_hash);
                        ct.mid_recorded = 1;
                        for (int i = 0; i < n; ++i) cand_z[i] = cat_tape_read_spin(&ct, i);
                        fv = count_violated(&inst, cand_z);
                        ac_v = fv;
                    }
                    cav_ms += c_ms; polish_ms += p_ms;
                    if (fv < final_v) {
                        final_v = fv;
                        after_cav_v = ac_v;
                        winning_ritz = rz;
                        memcpy(best_z, cand_z, (size_t)n * sizeof(int));
                    }
                    if (final_v == 0 || (!inst.is_prg5 && (double)(m - 2 * final_v) > sig_e_thresh)) break;
                }
                if (final_v == 0 || (!inst.is_prg5 && (double)(m - 2 * final_v) > sig_e_thresh)) break;
            }

            /* Public early exit: exact 0 violations (prg5) OR information-theoretically locked LPN basin */
            double best_e = (double)(m - 2 * final_v);
            if (final_v == 0 || (!inst.is_prg5 && best_e > sig_e_thresh) || beta_end < 1e-6) break;

            if (cyc + 1 < max_cycles) {
                double tr0 = now_ms();
                for (int r = 0; r < nk; ++r) {
                    float *tmp = V[r]; V[r] = U_keep[r]; U_keep[r] = tmp;
                }
                float *tmp_res = V[nk]; V[nk] = V[m_used]; V[m_used] = tmp_res;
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

    int verified_v = count_violated(&inst, best_z);
    double final_energy = (double)(m - 2 * verified_v);
    double z_score = final_energy / sqrt((double)m);
    cat_tape_uncompute_and_verify(&ct, skip_uncompute);
    char pre_hex[65], mid_hex[65], post_hex[65];
    sha256_hex(ct.pre_hash, pre_hex);
    sha256_hex(ct.mid_hash, mid_hex);
    sha256_hex(ct.post_hash, post_hex);
    double total_ms = now_ms() - t_start;

    char *bits = (char *)malloc((size_t)n + 1);
    for (int i = 0; i < n; ++i) bits[i] = (best_z[i] < 0) ? '1' : '0';
    bits[n] = '\0';

    printf("{\"kind\": \"%s\", \"mode\": \"%s\", \"n\": %d, \"m\": %d, \"seed\": %llu, "
           "\"cycles_used\": %d, \"winning_ritz\": %d, \"lanczos_iters\": %d, "
           "\"k2_lambda_max\": %.6f, \"k2_ritz_res\": %.3e, "
           "\"raw_seed_violated\": %d, \"after_cavity_violated\": %d, \"final_violated\": %d, "
           "\"final_energy\": %.1f, \"public_z_score\": %.3f, \"isd_trials\": %d, \"isd_full_rank\": %d, "
           "\"k2_ms\": %.2f, \"yreg_ms\": %.2f, \"cavity_ms\": %.2f, \"polish_ms\": %.2f, \"total_ms\": %.2f, "
           "\"catalytic_sha256_restored\": %s, \"tape_pre_sha256\": \"%s\", "
           "\"tape_mid_sha256\": \"%s\", \"tape_post_sha256\": \"%s\", "
           "\"recovered_bits\": \"%s\"}\n",
           inst.is_prg5 ? "prg5" : "lpn3", mode, n, m, (unsigned long long)seed,
           cycles_used, winning_ritz, lanczos_iters,
           lam_max, ritz_res,
           raw_seed_v, after_cav_v, verified_v,
           final_energy, z_score, isd_trials, isd_full_rank,
           k2_ms, yreg_ms, cav_ms, polish_ms, total_ms,
           ct.restored ? "true" : "false", pre_hex, mid_hex, post_hex, bits);

    cat_tape_free(&ct);
    free(bits); free(best_z); free(soft); free(cand_z);
    free_lpn(&inst);
    return 0;
}
