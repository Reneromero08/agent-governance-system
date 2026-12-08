#ifndef CAT_CAS_TIMING_CUSTODY_H
#define CAT_CAS_TIMING_CUSTODY_H

#include "rdtsc.h"

#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

static inline int pin_to_core(int core) {
    cpu_set_t cpuset;
    cpu_set_t checkset;

    if (core < 0 || core >= CPU_SETSIZE) {
        return -1;
    }

    CPU_ZERO(&cpuset);
    CPU_SET((size_t)core, &cpuset);
    if (sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) != 0) {
        perror("sched_setaffinity");
        return -1;
    }
    CPU_ZERO(&checkset);
    if (sched_getaffinity(0, sizeof(cpu_set_t), &checkset) != 0) {
        perror("sched_getaffinity");
        return -1;
    }
    if (!CPU_ISSET((size_t)core, &checkset) || CPU_COUNT(&checkset) != 1) {
        return -1;
    }
    return 0;
}

/*
 * Allocate page-touched aligned memory without mlock.  Worker hammer buffers
 * use this path so they cannot exhaust the mlock limit.
 */
static inline void *aligned_alloc_touched(size_t size, size_t align) {
    void *buf = NULL;
    volatile unsigned char *vp;
    size_t i;

    if (posix_memalign(&buf, align, size) != 0) {
        return NULL;
    }
    if (size == 0) {
        return buf;
    }

    memset(buf, 0, size);
    vp = (volatile unsigned char *)buf;
    for (i = 0; i < size; i += 4096) {
        vp[i] = (unsigned char)i;
    }
    return buf;
}

/*
 * Allocate page-touched aligned memory and attempt mlock.  Sets *mlock_ok to 1
 * on success or 0 on failure so custody callers can verify or fail closed.
 */
static inline void *aligned_alloc_mlock_ex(size_t size, size_t align, int *mlock_ok) {
    void *buf = aligned_alloc_touched(size, align);
    int locked = 0;

    if (buf != NULL && size != 0) {
        if (mlock(buf, size) == 0) {
            locked = 1;
        }
    }
    if (mlock_ok != NULL) {
        *mlock_ok = locked;
    }
    return buf;
}

static inline void *aligned_alloc_mlock(size_t size, size_t align) {
    int locked = 0;
    return aligned_alloc_mlock_ex(size, align, &locked);
}

static inline int custody_verify_buffer(const uint8_t *buf, size_t len,
                                        uint64_t expected_fnv1a) {
    if (buf == NULL && len != 0) {
        return 0;
    }
    return fnv1a_64(buf, len) == expected_fnv1a ? 1 : 0;
}

#endif /* CAT_CAS_TIMING_CUSTODY_H */
