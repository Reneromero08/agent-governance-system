/*
 * E215: the memory-reduced grouped-FFT sparse QPE at N=16383 and N=32767.
 *
 * The double-precision 45-qubit FFT array would be 17 GB; this harness uses a complex64
 * FFT array, a half power spectrum by conjugate symmetry, and a one-byte group index. It
 * keeps the same exact grouped-FFT marginal, with a stated float precision.
 *
 * usage: E215_qpe N a
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <sys/resource.h>
#include <omp.h>

typedef struct { float re, im; } cpxf;

static uint32_t modpow_u32(uint32_t a, uint32_t e, uint32_t n) {
    uint64_t r = 1 % n, b = a % n;
    while (e) {
        if (e & 1) r = (r * b) % n;
        b = (b * b) % n;
        e >>= 1;
    }
    return (uint32_t)r;
}

static int order_u32(uint32_t a, uint32_t n) {
    uint64_t x = a % n;
    for (int k = 1; k <= (int)n; k++) {
        if (x == 1) return k;
        x = (x * a) % n;
    }
    return 0;
}

static int recover(int n, int a, long long x, int t) {
    long long num = x, den = 1LL << t;
    long long p_prev = 0, q_prev = 1, p_cur = 1, q_cur = 0;
    while (den) {
        long long quot = num / den;
        long long p_new = quot * p_cur + p_prev;
        long long q_new = quot * q_cur + q_prev;
        p_prev = p_cur; p_cur = p_new;
        q_prev = q_cur; q_cur = q_new;
        long long rem = num - quot * den;
        num = den; den = rem;
        long long cand = q_cur;
        if (cand > 0) {
            for (long long mult = 1; mult <= (long long)n / cand; mult++) {
                long long trial = cand * mult;
                if (modpow_u32((uint32_t)a, (uint32_t)trial, (uint32_t)n) == 1)
                    return (int)trial;
            }
        }
    }
    return -1;
}

static void fft_forward_f(cpxf *a, long long n) {
    for (long long i = 1, j = 0; i < n; i++) {
        long long bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { cpxf t = a[i]; a[i] = a[j]; a[j] = t; }
    }
    int log2n = __builtin_ctzll((unsigned long long)n);
    for (int l = 1; l <= log2n; l++) {
        long long len = 1LL << l, half = len >> 1;
        double ang = -2.0 * M_PI / (double)len;
        double wlr = cos(ang), wli = sin(ang);
        #pragma omp parallel for schedule(static)
        for (long long blk = 0; blk < n; blk += len) {
            double wr = 1.0, wi = 0.0;
            for (long long k = 0; k < half; k++) {
                cpxf u = a[blk + k], v = a[blk + k + half];
                double tr = (double)v.re * wr - (double)v.im * wi;
                double ti = (double)v.re * wi + (double)v.im * wr;
                a[blk + k].re = (float)((double)u.re + tr);
                a[blk + k].im = (float)((double)u.im + ti);
                a[blk + k + half].re = (float)((double)u.re - tr);
                a[blk + k + half].im = (float)((double)u.im - ti);
                double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "usage: %s N a\n", argv[0]); return 2; }
    int N = atoi(argv[1]);
    int a = atoi(argv[2]);
    if (N < 4 || a < 2) { fprintf(stderr, "bad parameters\n"); return 2; }
    int w = 0;
    while ((1 << w) < N) w++;
    int t = 2 * w;
    long long Q = 1LL << t;
    int r_true = order_u32((uint32_t)a, (uint32_t)N);
    printf("N=%d a=%d n=%d t=%d Q=%lld r=%d mode=single_half\n", N, a, w, t, Q, r_true);

    uint8_t *gidx = (uint8_t *)malloc((size_t)Q);
    cpxf *ind = (cpxf *)malloc((size_t)Q * sizeof(cpxf));
    double *P = (double *)calloc((size_t)(Q / 2 + 1), sizeof(double));
    if (!gidx || !ind || !P) { fprintf(stderr, "alloc failed\n"); return 1; }

    uint8_t *g_of_v = (uint8_t *)malloc((size_t)N);
    if (!g_of_v) { fprintf(stderr, "alloc g_of_v failed\n"); return 1; }
    memset(g_of_v, 255, (size_t)N);
    for (int g = 0; g < r_true; g++)
        g_of_v[modpow_u32((uint32_t)a, (uint32_t)g, (uint32_t)N)] = (uint8_t)g;
    uint32_t v = 1 % (uint32_t)N;
    for (long long x = 0; x < Q; x++) {
        gidx[x] = g_of_v[v];
        v = (uint32_t)(((uint64_t)v * (uint64_t)a) % (uint64_t)N);
    }

    double t0 = omp_get_wtime();
    for (int g = 0; g < r_true; g++) {
        #pragma omp parallel for schedule(static)
        for (long long x = 0; x < Q; x++) {
            ind[x].re = (gidx[x] == (uint8_t)g) ? 1.0f : 0.0f;
            ind[x].im = 0.0f;
        }
        fft_forward_f(ind, Q);
        #pragma omp parallel for schedule(static)
        for (long long x = 0; x <= Q / 2; x++)
            P[x] += (double)ind[x].re * ind[x].re + (double)ind[x].im * ind[x].im;
    }
    double norm = 1.0 / ((double)Q * (double)Q);
    #pragma omp parallel for schedule(static)
    for (long long x = 0; x <= Q / 2; x++) P[x] *= norm;
    double t1 = omp_get_wtime();

    double sum_half = 0.0, succ_half = 0.0;
    int good0 = 0, goodN = 0;
    for (long long j = 0; j <= Q / 2; j++) {
        double p = P[j];
        sum_half += p;
        int good = (p > 1e-12 && recover(N, a, j, t) == r_true);
        if (good) succ_half += p;
        if (j == 0) good0 = good;
        if (j == Q / 2) goodN = good;
    }
    double p0 = P[0], pn = P[Q / 2];
    double sumP = 2.0 * sum_half - p0 - pn;
    double succ = 2.0 * succ_half - (good0 ? p0 : 0.0) - (goodN ? pn : 0.0);
    double t2 = omp_get_wtime();

    long long qft = (long long)t * (t + 1) / 2;
    long long modmul = (long long)t * w * w;
    long long gates = qft + modmul;
    double dense_gib = (double)Q * (double)(1LL << w) * 16.0 / (double)(1LL << 30);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double rss_gib = (double)ru.ru_maxrss / (double)(1 << 20);
    printf("RESULT N=%d n=%d t=%d Q=%lld r=%d sumP=%.9f success=%.9f "
           "gates=%lld qubits=%d compiled=%d dense_gib=%.0f rss_gib=%.2f "
           "fft_s=%.1f success_s=%.1f total_s=%.1f mode=single_half\n",
           N, w, t, Q, r_true, sumP, succ, gates, 3 * w, 2 * w + 2,
           dense_gib, rss_gib, t1 - t0, t2 - t1, t2 - t0);
    free(g_of_v); free(P); free(ind); free(gidx);
    return 0;
}
