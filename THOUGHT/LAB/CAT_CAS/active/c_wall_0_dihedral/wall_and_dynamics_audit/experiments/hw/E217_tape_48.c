/*
 * E217: the 48-qubit nested six-step FFT on the packed catalytic tape.
 *
 * The full Q complex64 array lives on two tape files (A and B) on the external drive. The
 * six-step FFT processes one row at a time in cache: row FFT, twiddle, blocked transpose,
 * row FFT. The power spectrum is accumulated in RAM; the tape files are unlinked and the
 * free space is verified.
 *
 * Input layout: A[j2*N1 + j1] = x[j1*N2 + j2] (transposed input), Q = N1*N2.
 * Output: B[k1*N2 + k2] = X[k1 + N1*k2].
 *
 * usage: E217_tape_48 N a tape_dir
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/resource.h>
#include <omp.h>

typedef struct { float re, im; } cpxf;
static inline uint8_t getg(const uint8_t *a, long long i) {
    return (uint8_t)((a[i >> 1] >> ((i & 1) * 4)) & 15);
}
static inline void setg(uint8_t *a, long long i, uint8_t v) {
    int sh = (int)((i & 1) * 4);
    a[i >> 1] = (uint8_t)((a[i >> 1] & ~(15u << sh)) | ((v & 15u) << sh));
}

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

static void fft_row(cpxf *a, long long n) {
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

static cpxf *map_tape(const char *path, size_t bytes) {
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) { perror("open tape"); return NULL; }
    if (ftruncate(fd, (off_t)bytes) != 0) { perror("ftruncate"); close(fd); return NULL; }
    void *p = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) { perror("mmap"); return NULL; }
    return (cpxf *)p;
}

static double free_gib(const char *dir) {
    struct statvfs st;
    if (statvfs(dir, &st) != 0) return -1.0;
    return (double)st.f_bavail * (double)st.f_frsize / (double)(1LL << 30);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s N a tape_dir\n", argv[0]); return 2; }
    int N = atoi(argv[1]);
    int a = atoi(argv[2]);
    const char *dir = argv[3];
    if (N < 4 || a < 2) { fprintf(stderr, "bad parameters\n"); return 2; }
    int w = 0;
    while ((1 << w) < N) w++;
    int t = 2 * w;
    long long Q = 1LL << t;
    int half_t = t / 2;
    long long N1 = 1LL << half_t, N2 = 1LL << (t - half_t);
    int r_true = order_u32((uint32_t)a, (uint32_t)N);
    if (r_true > 16) { fprintf(stderr, "order %d does not fit the 4-bit group index\n", r_true); return 2; }
    if (N1 * N2 != Q) { fprintf(stderr, "bad split\n"); return 2; }

    size_t tape_bytes = (size_t)Q * sizeof(cpxf);
    double free0 = free_gib(dir);
    char pa[512], pb[512];
    snprintf(pa, sizeof(pa), "%s/e216_a_%d.bin", dir, (int)getpid());
    snprintf(pb, sizeof(pb), "%s/e216_b_%d.bin", dir, (int)getpid());
    cpxf *A = map_tape(pa, tape_bytes);
    cpxf *B = map_tape(pb, tape_bytes);
    if (!A || !B) return 1;
    printf("N=%d a=%d n=%d t=%d Q=%lld N1=%lld N2=%lld r=%d mode=nested_tape_pack4\n",
           N, a, w, t, Q, N1, N2, r_true);

    uint8_t *gidx = (uint8_t *)calloc((size_t)((Q + 1) / 2), 1);
    uint8_t *gt = (uint8_t *)calloc((size_t)((Q + 1) / 2), 1);
    float *P = (float *)calloc((size_t)(Q / 2 + 1), sizeof(float));
    uint8_t *g_of_v = (uint8_t *)malloc((size_t)N);
    if (!gidx || !gt || !P || !g_of_v) { fprintf(stderr, "alloc failed\n"); return 1; }
    memset(g_of_v, 255, (size_t)N);
    for (int g = 0; g < r_true; g++)
        g_of_v[modpow_u32((uint32_t)a, (uint32_t)g, (uint32_t)N)] = (uint8_t)g;
    uint32_t v = 1 % (uint32_t)N;
    for (long long x = 0; x < Q; x++) {
        setg(gidx, x, g_of_v[v]);
        v = (uint32_t)(((uint64_t)v * (uint64_t)a) % (uint64_t)N);
    }
    #pragma omp parallel for schedule(static)
    for (long long j2 = 0; j2 < N2; j2++)
        for (long long j1 = 0; j1 < N1; j1++)
            setg(gt, j2 * N1 + j1, getg(gidx, j1 * N2 + j2));

    int nth = omp_get_max_threads();
    long long rowmax = N1 > N2 ? N1 : N2;
    cpxf *rowbuf = (cpxf *)malloc((size_t)nth * rowmax * sizeof(cpxf));
    const int BLK = 64;
    cpxf *blkbuf = (cpxf *)malloc((size_t)nth * BLK * BLK * sizeof(cpxf));
    if (!rowbuf || !blkbuf) { fprintf(stderr, "row alloc failed\n"); return 1; }

    double t0 = omp_get_wtime();
    for (int g = 0; g < r_true; g++) {
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < Q; i++) A[i].re = (getg(gt, i) == (uint8_t)g) ? 1.0f : 0.0f;
        #pragma omp parallel for schedule(static)
        for (long long i = 0; i < Q; i++) A[i].im = 0.0f;

        /* step 1: FFT each row j2 over j1, twiddle W_Q^(j2*k1) */
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            cpxf *row = rowbuf + (size_t)tid * rowmax;
            #pragma omp for schedule(static)
            for (long long j2 = 0; j2 < N2; j2++) {
                memcpy(row, A + j2 * N1, (size_t)N1 * sizeof(cpxf));
                fft_row(row, N1);
                double ang = -2.0 * M_PI * (double)j2 / (double)Q;
                double wlr = cos(ang), wli = sin(ang);
                double wr = 1.0, wi = 0.0;
                for (long long k1 = 0; k1 < N1; k1++) {
                    double tr = (double)row[k1].re * wr - (double)row[k1].im * wi;
                    double ti = (double)row[k1].re * wi + (double)row[k1].im * wr;
                    row[k1].re = (float)tr; row[k1].im = (float)ti;
                    double nwr = wr * wlr - wi * wli;
                    wi = wr * wli + wi * wlr; wr = nwr;
                }
                memcpy(A + j2 * N1, row, (size_t)N1 * sizeof(cpxf));
            }
        }

        /* step 3: blocked transpose A[j2*N1+j1] -> B[j1*N2+j2] */
        long long nb1 = (N1 + BLK - 1) / BLK, nb2 = (N2 + BLK - 1) / BLK;
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            cpxf *blk = blkbuf + (size_t)tid * BLK * BLK;
            #pragma omp for schedule(static)
            for (long long bidx = 0; bidx < nb1 * nb2; bidx++) {
                long long k0 = (bidx / nb2) * BLK;
                long long j0 = (bidx % nb2) * BLK;
                long long kend = k0 + BLK < N1 ? k0 + BLK : N1;
                long long jend = j0 + BLK < N2 ? j0 + BLK : N2;
                long long bw = kend - k0, bh = jend - j0;
                for (long long j = 0; j < bh; j++)
                    for (long long k = 0; k < bw; k++)
                        blk[j * bw + k] = A[(j0 + j) * N1 + (k0 + k)];
                for (long long k = 0; k < bw; k++)
                    for (long long j = 0; j < bh; j++)
                        B[(k0 + k) * N2 + (j0 + j)] = blk[j * bw + k];
            }
        }

        /* step 4: FFT each row k1 over j2 */
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            cpxf *row = rowbuf + (size_t)tid * rowmax;
            #pragma omp for schedule(static)
            for (long long k1 = 0; k1 < N1; k1++) {
                memcpy(row, B + k1 * N2, (size_t)N2 * sizeof(cpxf));
                fft_row(row, N2);
                memcpy(B + k1 * N2, row, (size_t)N2 * sizeof(cpxf));
            }
        }

        /* step 5: P[j] = |B[k1*N2+k2]|^2, j = k1 + N1*k2 */
        #pragma omp parallel for schedule(static)
        for (long long j = 0; j <= Q / 2; j++) {
            long long k1 = j % N1, k2 = j / N1;
            cpxf z = B[k1 * N2 + k2];
            P[j] += (float)((double)z.re * z.re + (double)z.im * z.im);
        }
    }
    double norm = 1.0 / ((double)Q * (double)Q);
    #pragma omp parallel for schedule(static)
    for (long long j = 0; j <= Q / 2; j++) P[j] *= (float)norm;
    double t1 = omp_get_wtime();

    double sum_half = 0.0, succ_half = 0.0;
    int good0 = 0, goodN = 0;
    for (long long j = 0; j <= Q / 2; j++) {
        double p = (double)P[j];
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
    double tape_gib = 2.0 * (double)tape_bytes / (double)(1LL << 30);
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    double rss_gib = (double)ru.ru_maxrss / (double)(1 << 20);

    msync(A, tape_bytes, MS_SYNC);
    msync(B, tape_bytes, MS_SYNC);
    munmap(A, tape_bytes);
    munmap(B, tape_bytes);
    unlink(pa);
    unlink(pb);
    double free1 = free_gib(dir);

    printf("RESULT N=%d n=%d t=%d Q=%lld r=%d sumP=%.9f success=%.9f "
           "gates=%lld qubits=%d compiled=%d dense_gib=%.0f rss_gib=%.2f "
           "tape_gib=%.2f free0=%.2f free1=%.2f fft_s=%.1f success_s=%.1f total_s=%.1f "
           "mode=nested_tape_pack4\n",
           N, w, t, Q, r_true, sumP, succ, gates, 3 * w, 2 * w + 2,
           dense_gib, rss_gib, tape_gib, free0, free1, t1 - t0, t2 - t1, t2 - t0);
    free(blkbuf); free(rowbuf); free(g_of_v); free(P); free(gt); free(gidx);
    return 0;
}
