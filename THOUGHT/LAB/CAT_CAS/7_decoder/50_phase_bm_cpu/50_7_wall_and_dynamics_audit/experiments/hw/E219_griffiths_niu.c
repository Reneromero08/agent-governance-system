/*
 * E219: the Griffiths-Niu semi-classical QPE, C/OpenMP.
 *
 * One work register v in C^N, one permutation buffer w, one post-measurement buffer v0.
 * The control register is t=2n sequential measurements; no 2^(2n) FFT. The space is
 * 3*N*16 bytes.
 *
 * usage: E219_griffiths N a shots kfile
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <sys/resource.h>
#include <omp.h>

typedef struct { double re, im; } cpx;

static inline cpx cmul(cpx x, cpx y) {
    cpx z = { x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re };
    return z;
}

static uint64_t modpow(uint64_t a, uint64_t e, uint64_t n) {
    uint64_t r = 1 % n, b = a % n;
    while (e) {
        if (e & 1) r = (r * b) % n;
        b = (b * b) % n;
        e >>= 1;
    }
    return r;
}

static int order_mod(uint64_t a, uint64_t n) {
    uint64_t x = a % n;
    for (uint64_t k = 1; k <= n; k++) {
        if (x == 1) return (int)k;
        x = (x * a) % n;
    }
    return 0;
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static double rng_double(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}

static uint64_t run_shot(uint64_t N, uint64_t a, int t, cpx *v, cpx *w, cpx *v0) {
    int bits[64];
    for (int s = 0; s < t; s++) {
        int j = t - 1 - s;
        uint64_t aj = modpow(a, 1ULL << j, N);
        #pragma omp parallel for schedule(static)
        for (long long y = 0; y < (long long)N; y++)
            w[(aj * (uint64_t)y) % N] = v[y];

        double phi = 0.0;
        for (int m = 0; m < s; m++)
            phi -= M_PI * (double)bits[m] * pow(2.0, (double)(m - s));
        cpx phase = { cos(phi), sin(phi) };

        double p0 = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:p0)
        for (long long y = 0; y < (long long)N; y++) {
            cpx wr = cmul(phase, w[y]);
            cpx z = { 0.5 * (v[y].re + wr.re), 0.5 * (v[y].im + wr.im) };
            v0[y] = z;
            p0 += z.re * z.re + z.im * z.im;
        }
        if (p0 < 0.0) p0 = 0.0;
        if (p0 > 1.0) p0 = 1.0;
        int ks = (rng_double() < p0) ? 0 : 1;
        bits[s] = ks;

        if (ks == 0) {
            double inv = 1.0 / sqrt(p0 > 1e-300 ? p0 : 1e-300);
            #pragma omp parallel for schedule(static)
            for (long long y = 0; y < (long long)N; y++) {
                v[y].re = v0[y].re * inv;
                v[y].im = v0[y].im * inv;
            }
        } else {
            double inv = 0.5 / sqrt((1.0 - p0) > 1e-300 ? (1.0 - p0) : 1e-300);
            #pragma omp parallel for schedule(static)
            for (long long y = 0; y < (long long)N; y++) {
                cpx wr = cmul(phase, w[y]);
                v[y].re = (v[y].re - wr.re) * inv;
                v[y].im = (v[y].im - wr.im) * inv;
            }
        }
        double norm2 = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:norm2)
        for (long long y = 0; y < (long long)N; y++)
            norm2 += v[y].re * v[y].re + v[y].im * v[y].im;
        double sinv = 1.0 / sqrt(norm2 > 1e-300 ? norm2 : 1e-300);
        #pragma omp parallel for schedule(static)
        for (long long y = 0; y < (long long)N; y++) {
            v[y].re *= sinv;
            v[y].im *= sinv;
        }
    }
    uint64_t k = 0;
    for (int s = 0; s < t; s++)
        if (bits[s]) k |= 1ULL << s;
    return k;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: %s N a shots kfile\n", argv[0]);
        return 2;
    }
    uint64_t N = strtoull(argv[1], NULL, 10);
    uint64_t a = strtoull(argv[2], NULL, 10);
    int shots = atoi(argv[3]);
    const char *kfile = argv[4];
    if (N < 4 || a < 2 || shots < 1) { fprintf(stderr, "bad parameters\n"); return 2; }

    int n = 0;
    while ((1ULL << n) < N) n++;
    int t = 2 * n;
    double t0 = omp_get_wtime();
    int r = order_mod(a, N);
    printf("N=%llu a=%llu n=%d t=%d r=%d shots=%d\n",
           (unsigned long long)N, (unsigned long long)a, n, t, r, shots);
    fflush(stdout);

    size_t bytes = (size_t)N * sizeof(cpx);
    cpx *v = (cpx *)malloc(bytes);
    cpx *w = (cpx *)malloc(bytes);
    cpx *v0 = (cpx *)malloc(bytes);
    if (!v || !w || !v0) { fprintf(stderr, "alloc failed\n"); return 1; }
    FILE *f = fopen(kfile, "w");
    if (!f) { fprintf(stderr, "fopen failed\n"); return 1; }

    for (int shot = 0; shot < shots; shot++) {
        memset(v, 0, bytes);
        v[1].re = 1.0;
        uint64_t k = run_shot(N, a, t, v, w, v0);
        fprintf(f, "%llu\n", (unsigned long long)k);
    }
    fclose(f);
    double t1 = omp_get_wtime();
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double rss_gib = (double)ru.ru_maxrss / (double)(1 << 20);
    printf("RESULT N=%llu a=%llu n=%d t=%d r=%d shots=%d time=%.2f rss_gib=%.2f\n",
           (unsigned long long)N, (unsigned long long)a, n, t, r, shots, t1 - t0, rss_gib);
    free(v0); free(w); free(v);
    return 0;
}
