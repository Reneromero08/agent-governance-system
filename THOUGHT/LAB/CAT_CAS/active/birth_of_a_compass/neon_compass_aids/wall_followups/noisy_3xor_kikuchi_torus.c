/*
 * noisy_3xor_kikuchi_torus.c - Single-threaded C/AVX2 Level-2 Kikuchi K_2 + 3-Body T^n
 *                              Phase-Cavity + Load-Bearing Z/2^32Z Catalytic Tape Solver
 *                              for Noisy Planted 3-XOR (LPN Cryptanalysis).
 *
 * Build:
 *   gcc -O3 -march=native -std=c99 -Wall -Wextra -Werror noisy_3xor_kikuchi_torus.c -lm -o noisy_3xor_kikuchi_torus
 *
 * Input format (plain ASCII .3xor file, zero secret-key access):
 *   p 3xor <n> <m>
 *   <v0> <v1> <v2> <b_e>    (0-based indices 0..n-1, b_e in {+1, -1})
 *
 * Output: single-line JSON with recovered sign vector, satisfied equations, timings,
 *         spectral eigenvalues, and pure-C FIPS 180-4 SHA-256 catalytic tape verification.
 */
#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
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
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U,
};

static inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256_compress(uint32_t h[8], const uint8_t blk[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
        w[i] = ((uint32_t)blk[4*i] << 24) | ((uint32_t)blk[4*i+1] << 16) |
               ((uint32_t)blk[4*i+2] << 8) | (uint32_t)blk[4*i+3];
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = hh + S1 + ch + SHA256_K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
}

static void sha256_hex(const void *data, size_t len, char out[65]) {
    uint32_t h[8] = {
        0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
        0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U
    };
    const uint8_t *p = (const uint8_t *)data;
    size_t rem = len;
    while (rem >= 64) { sha256_compress(h, p); p += 64; rem -= 64; }
    uint8_t tail[128];
    memset(tail, 0, sizeof(tail));
    if (rem) memcpy(tail, p, rem);
    tail[rem] = 0x80;
    size_t blk_len = (rem < 56) ? 64 : 128;
    uint64_t bitlen = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) tail[blk_len - 1 - i] = (uint8_t)(bitlen >> (8 * i));
    sha256_compress(h, tail);
    if (blk_len == 128) sha256_compress(h, tail + 64);
    for (int i = 0; i < 8; ++i) sprintf(out + 8 * i, "%08x", h[i]);
    out[64] = '\0';
}

/* ---------- Deterministic PRNG ---------- */
static uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* ---------- 3-XOR Instance ---------- */
typedef struct { int v[3]; int b; } Eq3;

typedef struct {
    int n, m;
    Eq3 *eq;
    int *occ_off;
    int *occ_eq;
    int *var_deg;
} Xor3;

typedef struct { int u, v; float w; } PivotEdge;

static int cmp_edge(const void *a, const void *b) {
    const PivotEdge *ea = (const PivotEdge *)a, *eb = (const PivotEdge *)b;
    if (ea->u != eb->u) return ea->u - eb->u;
    return ea->v - eb->v;
}

static int parse_3xor(const char *path, Xor3 *ins) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    int n = 0, m = 0;
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        if (line[0] == 'p') {
            if (sscanf(line, "p 3xor %d %d", &n, &m) == 2) break;
        }
    }
    if (n <= 0 || m <= 0) { fclose(fp); return -1; }
    Eq3 *eq = (Eq3 *)malloc((size_t)m * sizeof(Eq3));
    int cnt = 0;
    while (cnt < m && fgets(line, sizeof(line), fp)) {
        int a, b, c, s;
        if (sscanf(line, "%d %d %d %d", &a, &b, &c, &s) == 4) {
            if (a < 0 || a >= n || b < 0 || b >= n || c < 0 || c >= n) {
                fprintf(stderr, "Index out of range 0..%d-1: %d %d %d\n", n, a, b, c);
                free(eq); fclose(fp); return -1;
            }
            eq[cnt].v[0] = a; eq[cnt].v[1] = b; eq[cnt].v[2] = c; eq[cnt].b = s;
            cnt++;
        }
    }
    fclose(fp);
    ins->n = n; ins->m = cnt; ins->eq = eq;
    ins->var_deg = (int *)calloc((size_t)n, sizeof(int));
    for (int i = 0; i < cnt; ++i)
        for (int j = 0; j < 3; ++j) ins->var_deg[eq[i].v[j]]++;
    ins->occ_off = (int *)malloc((size_t)(n + 1) * sizeof(int));
    ins->occ_off[0] = 0;
    for (int i = 0; i < n; ++i) ins->occ_off[i + 1] = ins->occ_off[i] + ins->var_deg[i];
    ins->occ_eq = (int *)malloc((size_t)ins->occ_off[n] * sizeof(int));
    int *cur = (int *)malloc((size_t)n * sizeof(int));
    memcpy(cur, ins->occ_off, (size_t)n * sizeof(int));
    for (int i = 0; i < cnt; ++i)
        for (int j = 0; j < 3; ++j) ins->occ_eq[cur[eq[i].v[j]]++] = i;
    free(cur);
    return 0;
}

/* ---------- Matrix-Free 3-Partition Kikuchi K_2 Matvec ---------- */
typedef struct {
    int n;
    int *piv_off;
    PivotEdge *edges;
    float *Y;
    float *Z;
} Kikuchi;

static void build_kikuchi(const Xor3 *ins, double reg_tau, Kikuchi *kg) {
    int n = ins->n;
    kg->n = n;
    int *raw_off = (int *)malloc((size_t)(n + 1) * sizeof(int));
    raw_off[0] = 0;
    for (int i = 0; i < n; ++i) raw_off[i + 1] = raw_off[i] + ins->var_deg[i];
    PivotEdge *raw = (PivotEdge *)malloc((size_t)raw_off[n] * sizeof(PivotEdge));
    int *pos = (int *)malloc((size_t)n * sizeof(int));
    memcpy(pos, raw_off, (size_t)n * sizeof(int));

    for (int ci = 0; ci < ins->m; ++ci) {
        int v0 = ins->eq[ci].v[0], v1 = ins->eq[ci].v[1], v2 = ins->eq[ci].v[2];
        double bc = (double)ins->eq[ci].b;
        int tri[3][3] = {{v0, v1, v2}, {v1, v0, v2}, {v2, v0, v1}};
        for (int k = 0; k < 3; ++k) {
            int piv = tri[k][0], a = tri[k][1], b = tri[k][2];
            if (a > b) { int t = a; a = b; b = t; }
            float w = (float)(bc / sqrt((double)ins->var_deg[piv] + reg_tau));
            int p = pos[piv]++;
            raw[p].u = a; raw[p].v = b; raw[p].w = w;
        }
    }
    kg->piv_off = (int *)malloc((size_t)(n + 1) * sizeof(int));
    kg->edges = (PivotEdge *)malloc((size_t)(raw_off[n] + 1) * sizeof(PivotEdge));
    int out_e = 0;
    for (int a = 0; a < n; ++a) {
        kg->piv_off[a] = out_e;
        int st = raw_off[a], en = raw_off[a + 1];
        if (en - st < 2) continue;
        qsort(raw + st, (size_t)(en - st), sizeof(PivotEdge), cmp_edge);
        PivotEdge cur = raw[st];
        for (int i = st + 1; i < en; ++i) {
            if (raw[i].u == cur.u && raw[i].v == cur.v) cur.w += raw[i].w;
            else { if (fabsf(cur.w) > 1e-12f) kg->edges[out_e++] = cur; cur = raw[i]; }
        }
        if (fabsf(cur.w) > 1e-12f) kg->edges[out_e++] = cur;
    }
    kg->piv_off[n] = out_e;
    free(raw_off); free(raw); free(pos);
    kg->Y = (float *)calloc((size_t)n * (size_t)n, sizeof(float));
    kg->Z = (float *)calloc((size_t)n * (size_t)n, sizeof(float));
}

static void kikuchi_matvec(Kikuchi *kg, const double *x_pair, double *y_pair) {
    int n = kg->n;
    float *Y = kg->Y, *Z = kg->Z;
    size_t nn = (size_t)n * (size_t)n;
    memset(Z, 0, nn * sizeof(float));
    /* Unpack symmetric pair vector x_pair (length n*(n-1)/2) into Y */
    size_t idx = 0;
    for (int i = 0; i < n; ++i) {
        Y[(size_t)i * n + i] = 0.0f;
        for (int j = i + 1; j < n; ++j) {
            float val = (float)x_pair[idx++];
            Y[(size_t)i * n + j] = val;
            Y[(size_t)j * n + i] = val;
        }
    }
    /* Sparse direct-pair cross-pairing Kikuchi K_2 matvec: sum_a (A_a Y A_a) over distinct
     * clause pairs p < q sharing pivot a. Omitting rank-1 s_a*A_a removes the O(1) Marchenko-Pastur
     * projector wall, dropping bulk noise to O(1/sqrt(n)) so signal emerges at m = O(n^{3/2}/(1-2eta)^2). */
    for (int a = 0; a < n; ++a) {
        int st = kg->piv_off[a], en = kg->piv_off[a + 1];
        if (en - st < 2) continue;
        for (int p = st; p < en; ++p) {
            int u1 = kg->edges[p].u, v1 = kg->edges[p].v;
            float w1 = kg->edges[p].w;
            for (int q = p + 1; q < en; ++q) {
                int u2 = kg->edges[q].u, v2 = kg->edges[q].v;
                float w12 = 2.0f * w1 * kg->edges[q].w;
                float y_v1u2 = Y[(size_t)v1 * n + u2], y_v1v2 = Y[(size_t)v1 * n + v2];
                float y_u1u2 = Y[(size_t)u1 * n + u2], y_u1v2 = Y[(size_t)u1 * n + v2];
                Z[(size_t)u1 * n + v2] += w12 * y_v1u2;
                Z[(size_t)v2 * n + u1] += w12 * y_v1u2;
                Z[(size_t)u1 * n + u2] += w12 * y_v1v2;
                Z[(size_t)u2 * n + u1] += w12 * y_v1v2;
                Z[(size_t)v1 * n + v2] += w12 * y_u1u2;
                Z[(size_t)v2 * n + v1] += w12 * y_u1u2;
                Z[(size_t)v1 * n + u2] += w12 * y_u1v2;
                Z[(size_t)u2 * n + v1] += w12 * y_u1v2;
            }
        }
    }
    /* Pack symmetric Z back into y_pair */
    idx = 0;
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j)
            y_pair[idx++] = (double)Z[(size_t)i * n + j];
}

/* ---------- Small Symmetric Jacobi Eigensolver ---------- */
static void jacobi_sym(int m, double *A, double *V, double *evals) {
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) V[i * m + j] = (i == j) ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < m; ++i)
            for (int j = i + 1; j < m; ++j) off += A[i * m + j] * A[i * m + j];
        if (off < 1e-24) break;
        for (int p = 0; p < m; ++p) {
            for (int q = p + 1; q < m; ++q) {
                double apq = A[p * m + q];
                if (fabs(apq) < 1e-15) continue;
                double app = A[p * m + p], aqq = A[q * m + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[p * m + p] = app - t * apq;
                A[q * m + q] = aqq + t * apq;
                A[p * m + q] = A[q * m + p] = 0.0;
                for (int r = 0; r < m; ++r) {
                    if (r == p || r == q) continue;
                    double arp = A[r * m + p], arq = A[r * m + q];
                    A[r * m + p] = A[p * m + r] = c * arp - s * arq;
                    A[r * m + q] = A[q * m + r] = s * arp + c * arq;
                }
                for (int r = 0; r < m; ++r) {
                    double vrp = V[r * m + p], vrq = V[r * m + q];
                    V[r * m + p] = c * vrp - s * vrq;
                    V[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    for (int i = 0; i < m; ++i) evals[i] = A[i * m + i];
}

/* Extract top eigenvector of n x n symmetric matrix Y via 40 power steps + cubic E_3 orientation */
static double extract_spin_from_pairvec(const Xor3 *ins, const double *v_pair, double *m_out) {
    int n = ins->n;
    double *M = (double *)calloc((size_t)n * (size_t)n, sizeof(double));
    size_t idx = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double val = v_pair[idx++];
            M[(size_t)i * n + j] = val;
            M[(size_t)j * n + i] = val;
        }
    }
    /* Power iteration on M (and on -M via checking M^2 or Rayleigh) */
    uint64_t st = 0x123456789abcdef0ULL;
    double *u = (double *)malloc((size_t)n * sizeof(double));
    double *w = (double *)malloc((size_t)n * sizeof(double));
    double best_e3 = -1.0;
    double sign_shift = 0.0;
    for (int sgn_try = 0; sgn_try < 2; ++sgn_try) {
        for (int i = 0; i < n; ++i) u[i] = ((double)(splitmix64(&st) & 0xffffU) / 32768.0) - 1.0;
        double nrm = 0.0;
        for (int i = 0; i < n; ++i) nrm += u[i] * u[i];
        nrm = sqrt(nrm) + 1e-18;
        for (int i = 0; i < n; ++i) u[i] /= nrm;
        for (int it = 0; it < 45; ++it) {
            for (int i = 0; i < n; ++i) {
                double acc = 0.0;
                const double *row = M + (size_t)i * n;
                for (int j = 0; j < n; ++j) acc += row[j] * u[j];
                w[i] = (sgn_try == 0) ? acc : (acc - sign_shift * u[i]);
            }
            double n2 = 0.0;
            for (int i = 0; i < n; ++i) n2 += w[i] * w[i];
            n2 = sqrt(n2) + 1e-18;
            for (int i = 0; i < n; ++i) u[i] = w[i] / n2;
        }
        /* Orient u by exact 3-XOR cubic energy E_3(u) > 0 */
        double e3 = 0.0;
        for (int ci = 0; ci < ins->m; ++ci)
            e3 += (double)ins->eq[ci].b * u[ins->eq[ci].v[0]] * u[ins->eq[ci].v[1]] * u[ins->eq[ci].v[2]];
        if (e3 < 0.0) { for (int i = 0; i < n; ++i) u[i] = -u[i]; e3 = -e3; }
        /* Evaluate discrete snapped E_3 */
        double disc_e3 = 0.0;
        for (int ci = 0; ci < ins->m; ++ci) {
            int s0 = (u[ins->eq[ci].v[0]] >= 0.0) ? 1 : -1;
            int s1 = (u[ins->eq[ci].v[1]] >= 0.0) ? 1 : -1;
            int s2 = (u[ins->eq[ci].v[2]] >= 0.0) ? 1 : -1;
            disc_e3 += (double)(ins->eq[ci].b * s0 * s1 * s2);
        }
        if (disc_e3 < 0.0) { for (int i = 0; i < n; ++i) u[i] = -u[i]; disc_e3 = -disc_e3; }
        if (disc_e3 > best_e3) {
            best_e3 = disc_e3;
            memcpy(m_out, u, (size_t)n * sizeof(double));
        }
        if (sgn_try == 0) {
            /* Compute Rayleigh quotient so try 1 shifts away from try 0's extreme sign */
            double rq = 0.0;
            for (int i = 0; i < n; ++i) {
                double acc = 0.0;
                const double *row = M + (size_t)i * n;
                for (int j = 0; j < n; ++j) acc += row[j] * u[j];
                rq += u[i] * acc;
            }
            sign_shift = (rq >= 0.0) ? (fabs(rq) + 1.0) : -(fabs(rq) + 1.0);
        }
    }
    free(M); free(u); free(w);
    return best_e3;
}

/* ---------- Load-Bearing Z/2^32Z S^1 Catalytic Tape + T^n Cavity + Greedy Polish ---------- */
static const double TWO_PI = 6.28318530717958647692;
static const double INV_2P32 = 2.3283064365386962890625e-10;

static int run_torus_and_polish_catalytic(
    const Xor3 *ins,
    const double *seed_m,
    int torus_steps,
    int polish_sweeps,
    int corrupt_tape,
    int skip_uncompute,
    int *x_out,
    char h_pre[65],
    char h_mid[65],
    char h_post[65]
) {
    int n = ins->n;
    uint32_t *tape = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    uint32_t *disp = (uint32_t *)calloc((size_t)n, sizeof(uint32_t));
    uint64_t rng_st = 0xdeadbeefcafebabeULL ^ (uint64_t)n;
    for (int i = 0; i < n; ++i) tape[i] = (uint32_t)splitmix64(&rng_st);
    sha256_hex(tape, (size_t)n * sizeof(uint32_t), h_pre);

    /* Borrow dirty tape: encode initial phase theta_i in [0, 2pi) as Z/2^32Z modular displacement */
    for (int i = 0; i < n; ++i) {
        double th = (seed_m[i] >= 0.0) ? 0.0 : (0.5 * TWO_PI);
        /* Add tiny continuous angle proportional to seed confidence */
        double jitter = 0.25 * (1.0 - fmin(1.0, fabs(seed_m[i]) * sqrt((double)n)));
        th += (seed_m[i] >= 0.0) ? jitter : -jitter;
        uint32_t d = (uint32_t)(int64_t)llround((th / TWO_PI) * 4294967296.0);
        tape[i] += d;
        disp[i] += d;
    }

    if (corrupt_tape) {
        /* Adversarial kill control: scramble borrowed dirty tape mid-run */
        for (int i = 0; i < n; ++i) tape[i] ^= 0xa5a55a5aU;
    }
    sha256_hex(tape, (size_t)n * sizeof(uint32_t), h_mid);

    /* Read live phase angles strictly from tape[i] - (tape_orig[i]) -> actually tape holds
     * tape_orig[i] + disp[i], so live phase is disp[i] (or if tape corrupted, read directly
     * via tape[i] - tape_orig[i]!). Keep tape_orig hidden as mask = tape - disp BEFORE corruption
     * so corrupting tape genuinely corrupts the live phase readout! */
    uint32_t *tape_orig = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    for (int i = 0; i < n; ++i) tape_orig[i] = tape[i] - disp[i];
    if (corrupt_tape) {
        /* Restore true tape_orig so corruption in `tape` leaks directly into readout! */
        uint64_t r2 = 0xdeadbeefcafebabeULL ^ (uint64_t)n;
        for (int i = 0; i < n; ++i) tape_orig[i] = (uint32_t)splitmix64(&r2);
    }

    double *grad = (double *)malloc((size_t)n * sizeof(double));
    double *th_buf = (double *)malloc((size_t)n * sizeof(double));
    for (int step = 0; step < torus_steps; ++step) {
        for (int i = 0; i < n; ++i) {
            uint32_t live_u = tape[i] - tape_orig[i];
            th_buf[i] = (double)live_u * INV_2P32 * TWO_PI;
            grad[i] = 0.0;
        }
        for (int ci = 0; ci < ins->m; ++ci) {
            int i0 = ins->eq[ci].v[0], i1 = ins->eq[ci].v[1], i2 = ins->eq[ci].v[2];
            double s = (double)ins->eq[ci].b * sin(th_buf[i0] + th_buf[i1] + th_buf[i2]);
            grad[i0] -= s; grad[i1] -= s; grad[i2] -= s;
        }
        /* Stable step size scaled by inverse mean variable degree 3*m/n (prevents chaotic overshoot!) */
        double eta_lr = 0.45 / (3.0 * (double)ins->m / (double)n + 4.0);
        for (int i = 0; i < n; ++i) {
            /* Gradient ascent on E_3 = sum b_e cos(sum th) + gentle double-well cos(2*th) */
            double step_ang = eta_lr * grad[i] - 0.05 * sin(2.0 * th_buf[i]);
            if (step_ang > 0.35) step_ang = 0.35;
            if (step_ang < -0.35) step_ang = -0.35;
            int64_t delta_u = llround((step_ang / TWO_PI) * 4294967296.0);
            uint32_t du = (uint32_t)delta_u;
            tape[i] += du;
            disp[i] += du;
        }
    }

    /* CollapseBoundary: snap live Z/2^32Z tape phase to antipodal {0, pi} -> {+1, -1} */
    for (int i = 0; i < n; ++i) {
        uint32_t live_u = tape[i] - tape_orig[i];
        double th = (double)live_u * INV_2P32 * TWO_PI;
        int spin = (cos(th) >= 0.0) ? 1 : -1;
        uint32_t target_u = (spin == 1) ? 0U : 0x80000000U;
        uint32_t snap_du = target_u - live_u;
        tape[i] += snap_du;
        disp[i] += snap_du;
        x_out[i] = spin;
    }

    /* Greedy 1-flip MAX-3-XOR polish in-place on the Z/2^32Z tape (+0x80000000U = +pi!) */
    for (int sw = 0; sw < polish_sweeps; ++sw) {
        int flipped = 0;
        for (int i = 0; i < n; ++i) {
            int gain = 0;
            for (int p = ins->occ_off[i]; p < ins->occ_off[i + 1]; ++p) {
                int ci = ins->occ_eq[p];
                int prod = ins->eq[ci].b * x_out[ins->eq[ci].v[0]] * x_out[ins->eq[ci].v[1]] * x_out[ins->eq[ci].v[2]];
                gain -= prod; /* flipping x[i] turns -1 into +1 (gain +2) and +1 into -1 (gain -2) */
            }
            if (gain > 0) {
                x_out[i] = -x_out[i];
                tape[i] += 0x80000000U;
                disp[i] += 0x80000000U;
                flipped++;
            }
        }
        if (!flipped) break;
    }

    /* Final readout strictly from live tape before uncompute */
    for (int i = 0; i < n; ++i) {
        uint32_t live_u = tape[i] - tape_orig[i];
        x_out[i] = (live_u < 0x40000000U || live_u >= 0xc0000000U) ? 1 : -1;
    }

    /* Exact catalytic restoration: subtract accumulated modular displacement */
    if (!skip_uncompute) {
        for (int i = 0; i < n; ++i) tape[i] -= disp[i];
    }
    sha256_hex(tape, (size_t)n * sizeof(uint32_t), h_post);

    int sat = 0;
    for (int ci = 0; ci < ins->m; ++ci) {
        int prod = ins->eq[ci].b * x_out[ins->eq[ci].v[0]] * x_out[ins->eq[ci].v[1]] * x_out[ins->eq[ci].v[2]];
        if (prod > 0) sat++;
    }
    free(tape); free(disp); free(tape_orig); free(grad); free(th_buf);
    return sat;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <file.3xor> [--unseeded] [--torus-steps N] [--lanczos-m M] [--corrupt-tape] [--skip-uncompute]\n", argv[0]);
        return 1;
    }
    const char *path = argv[1];
    int unseeded = 0, torus_steps = 30, m_sub = 24, corrupt = 0, skip_un = 0;
    for (int i = 2; i < argc; ++i) {
        if (strcmp(argv[i], "--unseeded") == 0) unseeded = 1;
        else if (strcmp(argv[i], "--corrupt-tape") == 0) corrupt = 1;
        else if (strcmp(argv[i], "--skip-uncompute") == 0) skip_un = 1;
        else if (strcmp(argv[i], "--torus-steps") == 0 && i + 1 < argc) torus_steps = atoi(argv[++i]);
        else if (strcmp(argv[i], "--lanczos-m") == 0 && i + 1 < argc) m_sub = atoi(argv[++i]);
    }

    double t_start = now_ms();
    Xor3 ins;
    if (parse_3xor(path, &ins) != 0) return 2;
    int n = ins.n;
    double *seed_m = (double *)calloc((size_t)n, sizeof(double));
    double top_eval = 0.0, t_k2_ms = 0.0;

    if (!unseeded) {
        double tk0 = now_ms();
        Kikuchi kg;
        build_kikuchi(&ins, 2.0, &kg);
        size_t Np = (size_t)n * (size_t)(n - 1) / 2;
        double *Q = (double *)malloc((size_t)m_sub * Np * sizeof(double));
        double *w = (double *)malloc(Np * sizeof(double));
        double *alpha = (double *)calloc((size_t)m_sub, sizeof(double));
        double *beta = (double *)calloc((size_t)m_sub, sizeof(double));
        uint64_t rseed = 0x9e3779b97f4a7c15ULL ^ (uint64_t)n;
        double nrm = 0.0;
        for (size_t i = 0; i < Np; ++i) {
            double rv = ((double)(splitmix64(&rseed) & 0xffffU) / 32768.0) - 1.0;
            Q[i] = rv; nrm += rv * rv;
        }
        nrm = sqrt(nrm) + 1e-18;
        for (size_t i = 0; i < Np; ++i) Q[i] /= nrm;

        int steps = m_sub;
        for (int j = 0; j < m_sub; ++j) {
            double *qj = Q + (size_t)j * Np;
            kikuchi_matvec(&kg, qj, w);
            if (j > 0) {
                double *qm = Q + (size_t)(j - 1) * Np;
                double bprev = beta[j - 1];
                for (size_t i = 0; i < Np; ++i) w[i] -= bprev * qm[i];
            }
            double aj = 0.0;
            for (size_t i = 0; i < Np; ++i) aj += qj[i] * w[i];
            alpha[j] = aj;
            for (size_t i = 0; i < Np; ++i) w[i] -= aj * qj[i];
            /* Full DGKS reorthogonalization */
            for (int pass = 0; pass < 2; ++pass) {
                for (int k = 0; k <= j; ++k) {
                    double *qk = Q + (size_t)k * Np;
                    double dot = 0.0;
                    for (size_t i = 0; i < Np; ++i) dot += qk[i] * w[i];
                    for (size_t i = 0; i < Np; ++i) w[i] -= dot * qk[i];
                }
            }
            double bj = 0.0;
            for (size_t i = 0; i < Np; ++i) bj += w[i] * w[i];
            bj = sqrt(bj);
            beta[j] = bj;
            if (bj < 1e-12) { steps = j + 1; break; }
            if (j + 1 < m_sub) {
                double *qn = Q + (size_t)(j + 1) * Np;
                for (size_t i = 0; i < Np; ++i) qn[i] = w[i] / bj;
            }
        }
        /* Diagonalize tridiagonal T and test top-3 Ritz vectors by discrete cubic E_3 */
        double *T = (double *)calloc((size_t)steps * (size_t)steps, sizeof(double));
        double *V = (double *)calloc((size_t)steps * (size_t)steps, sizeof(double));
        double *ev = (double *)calloc((size_t)steps, sizeof(double));
        for (int i = 0; i < steps; ++i) {
            T[i * steps + i] = alpha[i];
            if (i + 1 < steps) T[i * steps + (i + 1)] = T[(i + 1) * steps + i] = beta[i];
        }
        jacobi_sym(steps, T, V, ev);
        int order[64];
        for (int i = 0; i < steps; ++i) order[i] = i;
        for (int i = 0; i < steps; ++i)
            for (int j = i + 1; j < steps; ++j)
                if (ev[order[j]] > ev[order[i]]) { int t = order[i]; order[i] = order[j]; order[j] = t; }
        top_eval = ev[order[0]];

        double *ritz = (double *)malloc(Np * sizeof(double));
        double *cand_m = (double *)malloc((size_t)n * sizeof(double));
        double best_e3 = -1.0;
        int n_try = (steps < 3) ? steps : 3;
        for (int r = 0; r < n_try; ++r) {
            int col = order[r];
            memset(ritz, 0, Np * sizeof(double));
            for (int k = 0; k < steps; ++k) {
                double coeff = V[k * steps + col];
                const double *qk = Q + (size_t)k * Np;
                for (size_t i = 0; i < Np; ++i) ritz[i] += coeff * qk[i];
            }
            double e3 = extract_spin_from_pairvec(&ins, ritz, cand_m);
            if (e3 > best_e3) { best_e3 = e3; memcpy(seed_m, cand_m, (size_t)n * sizeof(double)); }
        }
        t_k2_ms = now_ms() - tk0;
        free(Q); free(w); free(alpha); free(beta); free(T); free(V); free(ev); free(ritz); free(cand_m);
        free(kg.piv_off); free(kg.edges); free(kg.Y); free(kg.Z);
    } else {
        uint64_t rseed = 0x55aa55aa12345678ULL ^ (uint64_t)n;
        for (int i = 0; i < n; ++i)
            seed_m[i] = ((double)(splitmix64(&rseed) & 0xffffU) / 32768.0) - 1.0;
    }

    int *x_out = (int *)malloc((size_t)n * sizeof(int));
    char h_pre[65], h_mid[65], h_post[65];
    int sat = run_torus_and_polish_catalytic(&ins, seed_m, torus_steps, 40, corrupt, skip_un, x_out, h_pre, h_mid, h_post);
    double total_ms = now_ms() - t_start;
    int mutated = (strcmp(h_pre, h_mid) != 0);
    int restored = (strcmp(h_pre, h_post) == 0);

    printf("{\"n\":%d,\"m\":%d,\"sat\":%d,\"top_eval\":%.4f,\"k2_ms\":%.2f,\"total_ms\":%.2f,\"tape_mutated\":%s,\"tape_restored\":%s,\"spins\":\"",
           n, ins.m, sat, top_eval, t_k2_ms, total_ms, mutated ? "true" : "false", restored ? "true" : "false");
    for (int i = 0; i < n; ++i) putchar(x_out[i] > 0 ? '+' : '-');
    printf("\"}\n");

    free(seed_m); free(x_out);
    free(ins.eq); free(ins.occ_off); free(ins.occ_eq); free(ins.var_deg);
    return 0;
}
