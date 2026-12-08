#ifndef CAT_CAS_TIMING_RDTSC_H
#define CAT_CAS_TIMING_RDTSC_H

/*
 * CAT_CAS shared timing primitives.
 *
 * The x86_64 path uses the exact serializing sequences from the 5_8 and 5_9
 * harnesses: cpuid + rdtsc for the start edge, rdtscp + cpuid for the end edge,
 * and clflush for cache-line eviction.  Non-x86 builds use a portable
 * CLOCK_MONOTONIC fallback so the shared code remains buildable.
 *
 * Build POSIX targets with -D_GNU_SOURCE where required by the host libc.
 */

#include <stddef.h>
#include <stdint.h>

#if defined(__x86_64__)

static inline uint64_t rdtsc_start(void) {
    unsigned hi, lo;
    __asm__ volatile(
        "cpuid\n\t"
        "rdtsc\n\t"
        : "=a"(lo), "=d"(hi)
        :
        : "%rbx", "%rcx"
    );
    return ((uint64_t)hi << 32) | lo;
}

static inline uint64_t rdtsc_end(void) {
    unsigned hi, lo;
    __asm__ volatile(
        "rdtscp\n\t"
        "mov %%eax, %0\n\t"
        "mov %%edx, %1\n\t"
        "cpuid\n\t"
        : "=r"(lo), "=r"(hi)
        :
        : "%rax", "%rbx", "%rcx", "%rdx"
    );
    return ((uint64_t)hi << 32) | lo;
}

#define CAT_CAS_HAS_HW_CLFLUSH 1

static inline void clflush(volatile void *p) {
    __asm__ volatile("clflush (%0)" :: "r"(p));
}

static inline int clflush_checked(volatile void *p) {
    clflush(p);
    return 0;
}

#else /* !defined(__x86_64__) */

#include <time.h>

static inline uint64_t cat_cas_monotonic_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0;
    }
    return ((uint64_t)ts.tv_sec * 1000000000ULL) + (uint64_t)ts.tv_nsec;
}

static inline uint64_t rdtsc_start(void) {
    return cat_cas_monotonic_ns();
}

static inline uint64_t rdtsc_end(void) {
    return cat_cas_monotonic_ns();
}

#define CAT_CAS_HAS_HW_CLFLUSH 0

static inline void clflush(volatile void *p) {
    (void)p;
}

static inline int clflush_checked(volatile void *p) {
    (void)p;
    return -1;
}

#endif /* defined(__x86_64__) */

#define FNV_OFFSET_BASIS 0xcbf29ce484222325ULL
#define FNV_PRIME 0x100000001b3ULL

static inline uint64_t fnv1a_64(const uint8_t *data, size_t len) {
    uint64_t hash = FNV_OFFSET_BASIS;
    size_t i;

    for (i = 0; i < len; i++) {
        hash ^= (uint64_t)data[i];
        hash *= FNV_PRIME;
    }
    return hash;
}

static inline uint64_t lcg_next(uint64_t *seed) {
    *seed = (*seed * 6364136223846793005ULL) + 1442695040888963407ULL;
    return *seed;
}

#endif /* CAT_CAS_TIMING_RDTSC_H */
