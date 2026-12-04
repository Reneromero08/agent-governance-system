/* E196: DRAM row-buffer and branch-predictor timing of the arithmetic orbit.
 *
 * The sender is not used. The orbit 3^x mod 256 drives either a DRAM pointer
 * chase (256 MB array, 1 MB stride) or a data-dependent branch. The per-trial
 * total is written to CSV. The expected orbit period is r=64, so the 512-trial
 * sequence has a bin at M/r=8.
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>

#define NM 256
#define R 64
#define TRIALS 512
#define CHAIN 256
#define ASIZE (256ULL << 20)

static inline uint64_t rdtsc_now(void) {
    unsigned hi, lo;
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi) ::);
    return ((uint64_t)hi << 32) | lo;
}

static uint64_t rng_s = 42;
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
    const char *csv_out = "E196_timing.csv";
    int trials = TRIALS;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--trials") && i + 1 < argc) trials = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv_out = argv[++i];
    }

    uint8_t *arr = malloc(ASIZE);
    if (!arr) { fprintf(stderr, "alloc failed\n"); return 1; }
    for (size_t i = 0; i < ASIZE; i += 4096) arr[i] = 1;
    fprintf(stderr, "array touched: %llu bytes\n", (unsigned long long)ASIZE);

    FILE *csv = fopen(csv_out, "w");
    if (!csv) { fprintf(stderr, "csv failed\n"); return 1; }
    fprintf(csv, "trial,mode,total,mean\n");

    int ops[CHAIN];
    const char *modes[] = {"dram", "dram_null", "branch", "branch_null"};
    for (int mi = 0; mi < 4; mi++) {
        const char *mode = modes[mi];
        fprintf(stderr, "=== mode=%s ===\n", mode);
        for (int t = 0; t < trials; t++) {
            int x0 = t % R;
            for (int j = 0; j < CHAIN; j++)
                ops[j] = (int)modpow(3, (uint64_t)(x0 + j), NM);
            if (strstr(mode, "null")) {
                for (int j = CHAIN - 1; j > 0; j--) {
                    int k = rng_int(j + 1);
                    int tmp = ops[j]; ops[j] = ops[k]; ops[k] = tmp;
                }
            }
            uint64_t acc = 0;
            uint64_t t0 = rdtsc_now();
            if (!strncmp(mode, "dram", 4)) {
                for (int j = 0; j < CHAIN; j++) {
                    size_t idx = (size_t)(((uint64_t)ops[j] * 1048576ULL) % ASIZE);
                    acc += arr[idx];
                }
            } else {
                for (int j = 0; j < CHAIN; j++) {
                    int v = ops[j];
                    if (v & 1) acc += (uint64_t)v;
                    else acc -= (uint64_t)v;
                }
            }
            uint64_t t1 = rdtsc_now();
            fprintf(csv, "%d,%s,%llu,%.3f\n", t, mode,
                    (unsigned long long)(t1 - t0), (double)(t1 - t0) / CHAIN);
            if (acc == 0xdeadbeefULL) fprintf(stderr, "impossible %llu\n",
                                             (unsigned long long)acc);
            if (t % 64 == 0) fprintf(stderr, "  trial %d/%d total=%llu\n", t + 1,
                                     trials, (unsigned long long)(t1 - t0));
        }
    }
    fclose(csv);
    free(arr);
    fprintf(stderr, "wrote %s\n", csv_out);
    return 0;
}
