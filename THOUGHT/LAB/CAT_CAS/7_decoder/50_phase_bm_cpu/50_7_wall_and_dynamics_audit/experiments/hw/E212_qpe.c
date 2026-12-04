/*
 * E212: the dense QPE statevector for the order-finding circuit.
 *
 * Layout: state[y * Q + x], value register y (W = 2^w rows), control register x (Q = 2^t
 * columns). The QFT runs along x, so every row is contiguous. The controlled modular
 * multiplication permutes y for the columns x with the control bit set; one per-thread
 * column buffer does the in-place permutation.
 *
 * No dense QFT matrix, no per-amplitude object, no copies of the state.
 *
 * usage: E212_qpe N a t w prob.bin
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <omp.h>

typedef struct { double re, im; } cpx;

static void fft_inplace(cpx *a, int n, int inverse) {
    for (int i = 1, j = 0; i < n; i++) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) { cpx t = a[i]; a[i] = a[j]; a[j] = t; }
    }
    for (int len = 2; len <= n; len <<= 1) {
        double ang = 2.0 * M_PI / (double)len * (inverse ? 1.0 : -1.0);
        cpx wl = { cos(ang), sin(ang) };
        int half = len >> 1;
        for (int i = 0; i < n; i += len) {
            cpx w = { 1.0, 0.0 };
            for (int k = 0; k < half; k++) {
                cpx u = a[i + k];
                cpx v = a[i + k + half];
                cpx t = { v.re * w.re - v.im * w.im, v.re * w.im + v.im * w.re };
                a[i + k].re = u.re + t.re; a[i + k].im = u.im + t.im;
                a[i + k + half].re = u.re - t.re; a[i + k + half].im = u.im - t.im;
                double nr = w.re * wl.re - w.im * wl.im;
                double ni = w.re * wl.im + w.im * wl.re;
                w.re = nr; w.im = ni;
            }
        }
    }
    if (inverse) {
        double inv = 1.0 / sqrt((double)n);
        for (int i = 0; i < n; i++) { a[i].re *= inv; a[i].im *= inv; }
    }
}

int main(int argc, char **argv) {
    if (argc != 6) {
        fprintf(stderr, "usage: %s N a t w prob.bin\n", argv[0]);
        return 2;
    }
    int N = atoi(argv[1]);
    int a = atoi(argv[2]);
    int t = atoi(argv[3]);
    int w = atoi(argv[4]);
    const char *out = argv[5];
    if (N < 2 || a < 2 || t < 1 || t > 24 || w < 1 || w > 16) {
        fprintf(stderr, "bad parameters\n");
        return 2;
    }
    size_t Q = (size_t)1 << t;
    size_t W = (size_t)1 << w;
    if (W < (size_t)N) { fprintf(stderr, "w too small for N\n"); return 2; }
    size_t cells = Q * W;
    size_t bytes = cells * sizeof(cpx);
    fprintf(stderr, "N=%d a=%d t=%d w=%d Q=%zu W=%zu cells=%zu bytes=%.3f GiB\n",
            N, a, t, w, Q, W, cells, (double)bytes / (1u << 30));

    cpx *state = (cpx *)calloc(cells, sizeof(cpx));
    if (!state) { fprintf(stderr, "calloc failed\n"); return 1; }
    double amp = 1.0 / sqrt((double)Q);
    for (size_t x = 0; x < Q; x++) { state[Q + x].re = amp; }

    int *perm = (int *)malloc(W * sizeof(int));
    if (!perm) { fprintf(stderr, "malloc perm failed\n"); return 1; }
    int nthreads = omp_get_max_threads();
    cpx *tmp = (cpx *)malloc((size_t)nthreads * W * sizeof(cpx));
    if (!tmp) { fprintf(stderr, "malloc tmp failed\n"); return 1; }

    double t0 = omp_get_wtime();
    for (int j = 0; j < t; j++) {
        long long power = 1;
        for (int k = 0; k < (1 << j); k++) power = (power * a) % N;
        for (size_t y = 0; y < W; y++)
            perm[y] = (y < (size_t)N) ? (int)((power * (long long)y) % N) : (int)y;
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            cpx *buf = tmp + (size_t)tid * W;
            #pragma omp for schedule(static)
            for (long long x = 0; x < (long long)Q; x++) {
                if (((x >> j) & 1) == 0) continue;
                for (size_t y = 0; y < W; y++) buf[y] = state[y * Q + (size_t)x];
                for (size_t y = 0; y < W; y++) state[(size_t)perm[y] * Q + (size_t)x] = buf[y];
            }
        }
    }
    double t1 = omp_get_wtime();

    #pragma omp parallel for schedule(static)
    for (long long y = 0; y < (long long)W; y++)
        fft_inplace(state + (size_t)y * Q, (int)Q, 1);
    double t2 = omp_get_wtime();

    double *prob = (double *)malloc(Q * sizeof(double));
    if (!prob) { fprintf(stderr, "malloc prob failed\n"); return 1; }
    #pragma omp parallel for schedule(static)
    for (long long j = 0; j < (long long)Q; j++) {
        double s = 0.0;
        for (size_t y = 0; y < W; y++) {
            cpx v = state[y * Q + (size_t)j];
            s += v.re * v.re + v.im * v.im;
        }
        prob[j] = s;
    }
    double t3 = omp_get_wtime();

    FILE *f = fopen(out, "wb");
    if (!f) { fprintf(stderr, "fopen failed\n"); return 1; }
    if (fwrite(prob, sizeof(double), Q, f) != Q) { fprintf(stderr, "fwrite failed\n"); return 1; }
    fclose(f);

    fprintf(stderr, "perm %.3fs  fft %.3fs  prob %.3fs  total %.3fs  threads %d\n",
            t1 - t0, t2 - t1, t3 - t2, t3 - t0, nthreads);
    free(prob); free(tmp); free(perm); free(state);
    return 0;
}
