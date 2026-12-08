/*
 * E214: the grouped-FFT sparse QPE at N=4095 and N=8191.
 *
 * The value register is a permutation of the exponent, so the control distribution is the
 * average of the periodograms of the orbit-value indicator groups. One complex FFT array,
 * one power array, one orbit array, one twiddle table. No dense 2^(3n) state, no QFT matrix.
 *
 * usage: E214_qpe N a
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <sys/resource.h>
#include <omp.h>

typedef struct { double re, im; } cpx;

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

static void fft_forward(cpx *a, long long n, const cpx *tw) {
    for (long long i = 1, j = 0; i < n; i++) {
        long long bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { cpx t = a[i]; a[i] = a[j]; a[j] = t; }
    }
    int log2n = __builtin_ctzll((unsigned long long)n);
    for (int l = 1; l <= log2n; l++) {
        long long len = 1LL << l, half = len >> 1, step = n / len;
        #pragma omp parallel for schedule(static)
        for (long long j = 0; j < n / 2; j++) {
            long long k = j & (half - 1);
            long long i = (j >> (l - 1)) << l;
            cpx w = tw[k * step];
            cpx u = a[i + k], v = a[i + k + half];
            cpx t = { v.re * w.re - v.im * w.im, v.re * w.im + v.im * w.re };
            a[i + k].re = u.re + t.re; a[i + k].im = u.im + t.im;
            a[i + k + half].re = u.re - t.re; a[i + k + half].im = u.im - t.im;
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
    printf("N=%d a=%d n=%d t=%d Q=%lld r=%d\n", N, a, w, t, Q, r_true);

    uint32_t *vals = (uint32_t *)malloc((size_t)Q * sizeof(uint32_t));
    cpx *ind = (cpx *)malloc((size_t)Q * sizeof(cpx));
    double *P = (double *)calloc((size_t)Q, sizeof(double));
    cpx *tw = (cpx *)malloc((size_t)(Q / 2) * sizeof(cpx));
    if (!vals || !ind || !P || !tw) { fprintf(stderr, "alloc failed\n"); return 1; }

    uint32_t v = 1 % (uint32_t)N;
    for (long long x = 0; x < Q; x++) {
        vals[x] = v;
        v = (uint32_t)(((uint64_t)v * (uint64_t)a) % (uint64_t)N);
    }
    for (long long m = 0; m < Q / 2; m++) {
        double ang = -2.0 * M_PI * (double)m / (double)Q;
        tw[m].re = cos(ang); tw[m].im = sin(ang);
    }

    double t0 = omp_get_wtime();
    for (int g = 0; g < r_true; g++) {
        uint32_t gv = modpow_u32((uint32_t)a, (uint32_t)g, (uint32_t)N);
        #pragma omp parallel for schedule(static)
        for (long long x = 0; x < Q; x++) {
            ind[x].re = (vals[x] == gv) ? 1.0 : 0.0;
            ind[x].im = 0.0;
        }
        fft_forward(ind, Q, tw);
        #pragma omp parallel for schedule(static)
        for (long long x = 0; x < Q; x++)
            P[x] += ind[x].re * ind[x].re + ind[x].im * ind[x].im;
    }
    double norm = 1.0 / ((double)Q * (double)Q);
    #pragma omp parallel for schedule(static)
    for (long long x = 0; x < Q; x++) P[x] *= norm;
    double t1 = omp_get_wtime();

    double sumP = 0.0, succ = 0.0;
    for (long long j = 0; j < Q; j++) {
        double p = P[j];
        sumP += p;
        if (p > 1e-12 && recover(N, a, j, t) == r_true) succ += p;
    }
    double t2 = omp_get_wtime();

    long long qft = (long long)t * (t + 1) / 2;
    long long modmul = (long long)t * w * w;
    long long gates = qft + modmul;
    double dense_gib = (double)Q * (double)(1LL << w) * 16.0 / (double)(1LL << 30);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double rss_gib = (double)ru.ru_maxrss / (double)(1 << 20);
    printf("RESULT N=%d n=%d t=%d Q=%lld r=%d sumP=%.12f success=%.12f "
           "gates=%lld qubits=%d compiled=%d dense_gib=%.2f rss_gib=%.2f "
           "fft_s=%.2f success_s=%.2f total_s=%.2f\n",
           N, w, t, Q, r_true, sumP, succ, gates, 3 * w, 2 * w + 2,
           dense_gib, rss_gib, t1 - t0, t2 - t1, t2 - t0);
    free(tw); free(P); free(ind); free(vals);
    return 0;
}
