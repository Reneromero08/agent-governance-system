/*
 * E220: the 2-array Griffiths-Niu QPE at 84 and 90 qubits.
 *
 * Two complex64 arrays v and w, one scalar scale. The permutation is applied through the
 * inverse power, and the measurement/backaction uses one inner product. No v0, no 3*N.
 *
 * usage: E220_griffiths2 N a shots kfile
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <sys/resource.h>
#include <omp.h>

typedef struct { float re, im; } cpxf;

static uint64_t modpow(uint64_t a, uint64_t e, uint64_t n) {
    uint64_t r = 1 % n, b = a % n;
    while (e) { if (e & 1) r = (r * b) % n; b = (b * b) % n; e >>= 1; }
    return r;
}

static uint64_t modinv(uint64_t a, uint64_t n) {
    int64_t t = 0, newt = 1;
    uint64_t r = n, newr = a % n;
    while (newr) {
        uint64_t q = r / newr;
        uint64_t tmp = r - q * newr; r = newr; newr = tmp;
        int64_t tmpt = t - (int64_t)q * newt; t = newt; newt = tmpt;
    }
    if (r != 1) return 0;
    if (t < 0) t += (int64_t)n;
    return (uint64_t)t;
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

static uint64_t run_shot(uint64_t N, uint64_t a, int t, cpxf *v, cpxf *w, int *bits) {
    double scale = 1.0;
    for (int s = 0; s < t; s++) {
        int j = t - 1 - s;
        uint64_t aj = modpow(a, 1ULL << j, N);
        uint64_t aji = modinv(aj, N);
        if (aji == 0) { aji = 1; }
        double Sre = 0.0, Sim = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:Sre,Sim)
        for (long long y = 0; y < (long long)N; y++) {
            cpxf vy = v[y], vz = v[(aji * (uint64_t)y) % N];
            Sre += (double)vy.re * vz.re + (double)vy.im * vz.im;
            Sim += (double)vy.re * vz.im - (double)vy.im * vz.re;
        }
        double phi = 0.0;
        for (int m = 0; m < s; m++)
            phi -= M_PI * (double)bits[m] * pow(2.0, (double)(m - s));
        double pr = cos(phi), pi = sin(phi);
        double rephase = pr * Sre - pi * Sim;
        double p0 = 0.5 * (1.0 + scale * scale * rephase);
        if (p0 < 0.0) p0 = 0.0;
        if (p0 > 1.0) p0 = 1.0;
        int ks = (rng_double() < p0) ? 0 : 1;
        bits[s] = ks;
        double sgn = (ks == 0) ? 1.0 : -1.0;
        double gre = sgn * pr, gim = sgn * pi;
        double den = (ks == 0) ? p0 : (1.0 - p0);
        if (den < 1e-300) den = 1e-300;
        double eff = scale * 0.5 / sqrt(den);
        double nrm = 0.0;
        #pragma omp parallel for schedule(static) reduction(+:nrm)
        for (long long u = 0; u < (long long)N; u++) {
            cpxf vu = v[u], wz = v[(aji * (uint64_t)u) % N];
            double re = (double)vu.re + gre * wz.re - gim * wz.im;
            double im = (double)vu.im + gre * wz.im + gim * wz.re;
            w[u].re = (float)(re * eff);
            w[u].im = (float)(im * eff);
            nrm += (re * eff) * (re * eff) + (im * eff) * (im * eff);
        }
        cpxf *tmp = v; v = w; w = tmp;
        scale = 1.0 / sqrt(nrm > 1e-300 ? nrm : 1e-300);
    }
    uint64_t k = 0;
    for (int s = 0; s < t; s++) if (bits[s]) k |= 1ULL << s;
    return k;
}

int main(int argc, char **argv) {
    if (argc != 5) { fprintf(stderr, "usage: %s N a shots kfile\n", argv[0]); return 2; }
    uint64_t N = strtoull(argv[1], NULL, 10);
    uint64_t a = strtoull(argv[2], NULL, 10);
    int shots = atoi(argv[3]);
    const char *kfile = argv[4];
    int n = 0;
    while ((1ULL << n) < N) n++;
    int t = 2 * n;
    double t0 = omp_get_wtime();
    int r = order_mod(a, N);
    printf("N=%llu a=%llu n=%d t=%d r=%d shots=%d\n",
           (unsigned long long)N, (unsigned long long)a, n, t, r, shots);
    fflush(stdout);
    size_t bytes = (size_t)N * sizeof(cpxf);
    cpxf *v = (cpxf *)malloc(bytes);
    cpxf *w = (cpxf *)malloc(bytes);
    if (!v || !w) { fprintf(stderr, "alloc failed\n"); return 1; }
    FILE *f = fopen(kfile, "w");
    if (!f) { fprintf(stderr, "fopen failed\n"); return 1; }
    int bits[64];
    for (int shot = 0; shot < shots; shot++) {
        memset(v, 0, bytes);
        v[1].re = 1.0f;
        uint64_t k = run_shot(N, a, t, v, w, bits);
        fprintf(f, "%llu\n", (unsigned long long)k);
        fflush(f);
    }
    fclose(f);
    double t1 = omp_get_wtime();
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double rss_gib = (double)ru.ru_maxrss / (double)(1 << 20);
    printf("RESULT N=%llu a=%llu n=%d t=%d r=%d shots=%d time=%.2f rss_gib=%.2f\n",
           (unsigned long long)N, (unsigned long long)a, n, t, r, shots, t1 - t0, rss_gib);
    free(w); free(v);
    return 0;
}
