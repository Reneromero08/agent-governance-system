/* EH-09 (Hardened): Live Cross-Cache Silicon Null-Model Kill-Test (Batched RDTSCP).
 *
 * Fixes Zen-3's 37-cycle RDTSCP quantization floor by batching inner_reps sweeps
 * inside each serialized CPUID+RDTSCP bracket so every tape size (256 B .. 48 MB)
 * spans >= 10,000 cycles per measurement sample, recovering sub-cycle per-sweep
 * resolution AND true dimensionless boundary-cloud thickness (rel_iqr = IQR/med,
 * cv = std/med) directly matching Phase 5.8R's target observable across all 4 tiers:
 *   L1D (<= 32 KB), L2 (64 KB .. 512 KB), L3 (1 MB .. 16 MB), DRAM (48 MB).
 * Verifies 100% bit-exact 64-bit FNV-1a catalytic restoration on every size.
 */
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
#include <cpuid.h>

static inline uint64_t rdtsc_start(void) {
    unsigned int eax, ebx, ecx, edx;
    __cpuid(0, eax, ebx, ecx, edx);
    uint32_t lo, hi;
    __asm__ __volatile__("rdtsc" : "=a"(lo), "=d"(hi) :: "memory");
    return ((uint64_t)hi << 32) | lo;
}

static inline uint64_t rdtscp_end(void) {
    uint32_t lo, hi, aux;
    __asm__ __volatile__("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux) :: "memory");
    unsigned int eax, ebx, ecx, edx;
    __cpuid(0, eax, ebx, ecx, edx);
    return ((uint64_t)hi << 32) | lo;
}

static uint64_t fnv1a_64(const uint8_t *buf, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint64_t)buf[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int cmp_dbl(const void *a, const void *b) {
    double va = *(const double *)a;
    double vb = *(const double *)b;
    return (va > vb) - (va < vb);
}

static void summarize_and_print(
    const char *mode,
    size_t n_bytes,
    size_t inner_reps,
    double *samples_per_sweep,
    size_t n_trials,
    uint64_t restore_fails
) {
    qsort(samples_per_sweep, n_trials, sizeof(double), cmp_dbl);
    size_t lo = n_trials / 50;
    size_t hi = n_trials - lo;
    if (hi <= lo + 2) {
        lo = 0;
        hi = n_trials;
    }
    size_t count = hi - lo;
    double mean = 0.0;
    for (size_t i = lo; i < hi; i++) mean += samples_per_sweep[i];
    mean /= (double)count;
    double var = 0.0;
    for (size_t i = lo; i < hi; i++) {
        double d = samples_per_sweep[i] - mean;
        var += d * d;
    }
    double std = (count > 1) ? __builtin_sqrt(var / (double)(count - 1)) : 0.0;
    double q25 = samples_per_sweep[n_trials / 4];
    double med = samples_per_sweep[n_trials / 2];
    double q75 = samples_per_sweep[(3 * n_trials) / 4];
    double iqr = q75 - q25;
    double rel_iqr = (med > 0.0) ? (iqr / med) : 0.0;
    double cv = (mean > 0.0) ? (std / mean) : 0.0;
    double cpb = (n_bytes > 0) ? (med / (double)n_bytes) : 0.0;
    printf(
        "ROW,%s,%zu,%zu,%zu,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%llu\n",
        mode, n_bytes, inner_reps, n_trials, med, mean, std, iqr, rel_iqr, cv, cpb,
        (unsigned long long)restore_fails
    );
}

static void run_catalytic_size(size_t n_bytes, size_t inner_reps, size_t n_trials) {
    uint8_t *tape = NULL;
    if (posix_memalign((void **)&tape, 64, n_bytes) != 0 || !tape) exit(2);

    uint64_t state = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n_bytes;
    for (size_t i = 0; i < n_bytes; i++) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        tape[i] = (uint8_t)((state * 2685821657736338717ULL) >> 56);
    }
    uint64_t h_init = fnv1a_64(tape, n_bytes);

    double *samples = (double *)malloc(n_trials * sizeof(double));
    if (!samples) exit(3);

    /* Warmup */
    for (int w = 0; w < 3; w++) {
        volatile uint8_t *vt = tape;
        for (size_t i = 0; i < n_bytes; i += 64) vt[i] ^= (uint8_t)((i >> 6) ^ 0x5Au);
        for (size_t i = 0; i < n_bytes; i += 64) vt[i] ^= (uint8_t)((i >> 6) ^ 0x5Au);
    }

    uint64_t fails = 0;
    for (size_t t = 0; t < n_trials; t++) {
        volatile uint8_t *vt = tape;
        uint64_t t0 = rdtsc_start();
        for (size_t r = 0; r < inner_reps; r++) {
            uint8_t kseed = (uint8_t)(((t * 37u) + (r * 13u) + 11u) & 0xFFu);
            for (size_t i = 0; i < n_bytes; i += 64) {
                vt[i] ^= (uint8_t)(kseed ^ (uint8_t)(i >> 6));
            }
            for (size_t i = 0; i < n_bytes; i += 64) {
                vt[i] ^= (uint8_t)(kseed ^ (uint8_t)(i >> 6));
            }
        }
        uint64_t t1 = rdtscp_end();
        samples[t] = (double)(t1 - t0) / (double)inner_reps;
        if ((t & 31u) == 0 || t + 1 == n_trials) {
            if (fnv1a_64(tape, n_bytes) != h_init) fails++;
        }
    }
    if (fnv1a_64(tape, n_bytes) != h_init) fails++;

    summarize_and_print("CATALYTIC_BATCHED", n_bytes, inner_reps, samples, n_trials, fails);
    free(samples);
    free(tape);
}

int main(void) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(2, &cpuset);
    (void)sched_setaffinity(0, sizeof(cpuset), &cpuset);

    const size_t sizes[] = {
        256, 512, 1024, 2048, 4096,
        16384, 32768,
        65536, 262144, 524288,
        1048576, 4194304, 16777216, 50331648
    };
    /* Batch inner sweeps so EVERY trial brackets >= 10,000 cycles (killing 37-cycle quantization) */
    const size_t inner_reps[] = {
        512, 256, 128, 64, 32,
        16, 8,
        4, 2, 1,
        1, 1, 1, 1
    };
    const size_t trials[] = {
        500, 500, 500, 500, 500,
        500, 500,
        400, 300, 300,
        250, 120, 60, 30
    };
    const size_t n_sizes = sizeof(sizes) / sizeof(sizes[0]);

    printf("HEADER,mode,n_bytes,inner_reps,n_trials,median_cyc,mean_cyc,std_cyc,iqr_cyc,rel_iqr,cv,cyc_per_byte,restore_fails\n");
    for (size_t i = 0; i < n_sizes; i++) {
        run_catalytic_size(sizes[i], inner_reps[i], trials[i]);
    }
    return 0;
}
