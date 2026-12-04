/* E197: poly(log N) branch-pattern timing.
 *
 * The orbit 3^x mod 256 is strided by R/L, so the branch pattern has length
 * L in {8,16,32} = {log N, 2 log N, 4 log N}. The per-trial total of a
 * data-dependent branch is written to CSV. The expected timing bin is M/L.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#define NM 256
#define R 64
#define TRIALS 512

static inline uint64_t rdtsc_now(void) {
    unsigned hi, lo;
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi) ::);
    return ((uint64_t)hi << 32) | lo;
}

static uint64_t rng_s = 197;
static uint64_t rng64(void) {
    uint64_t x = rng_s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_s = x;
    return x * 0x2545F4914F6CDD1DULL;
}
static int rng_int(int n) { return (int)(rng64() % (uint64_t)n); }

static uint64_t modpow(uint64_t a, uint64_t x, uint64_t m) {
    uint64_t r = 1 % m;
    a %= m;
    while (x) {
        if (x & 1) r = (r * a) % m;
        a = (a * a) % m;
        x >>= 1;
    }
    return r;
}

int main(int argc, char **argv) {
    const char *csv_out = "E197_branch_log.csv";
    int trials = TRIALS;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--trials") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv_out = argv[++i];
    }
    FILE *csv = fopen(csv_out, "w");
    if (!csv) return 1;
    fprintf(csv, "trial,mode,L,total,mean\n");

    int Ls[3] = {8, 16, 32};
    int ops[64];
    const char *tags[3] = {"log8", "log16", "log32"};
    for (int li = 0; li < 3; li++) {
        int L = Ls[li];
        int stride = R / L;
        for (int null = 0; null < 2; null++) {
            char mode[32];
            snprintf(mode, sizeof(mode), "%s%s", tags[li], null ? "_null" : "");
            fprintf(stderr, "=== mode=%s L=%d stride=%d ===\n", mode, L, stride);
            for (int t = 0; t < trials; t++) {
                int x0 = t % L;
                for (int j = 0; j < L; j++)
                    ops[j] = (int)modpow(3, (uint64_t)(x0 + stride * j), NM);
                if (null)
                    for (int j = L - 1; j > 0; j--) {
                        int k = rng_int(j + 1);
                        int tmp = ops[j]; ops[j] = ops[k]; ops[k] = tmp;
                    }
                uint64_t acc = 0;
                uint64_t t0 = rdtsc_now();
                for (int j = 0; j < L; j++) {
                    int v = ops[j];
                    if (v & 1) acc += (uint64_t)v;
                    else acc -= (uint64_t)v;
                }
                uint64_t t1 = rdtsc_now();
                fprintf(csv, "%d,%s,%d,%llu,%.3f\n", t, mode, L,
                        (unsigned long long)(t1 - t0),
                        (double)(t1 - t0) / L);
                if (acc == 0xdeadbeefULL) fprintf(stderr, "impossible\n");
                if (t % 64 == 0) fprintf(stderr, "  trial %d/%d total=%llu\n",
                                         t + 1, trials, (unsigned long long)(t1 - t0));
            }
        }
    }
    fclose(csv);
    fprintf(stderr, "wrote %s\n", csv_out);
    return 0;
}
