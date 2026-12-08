/*
 * CAT_CAS shared worker pool.
 *
 * Extracted from the 5_8 harness (phase5_8_workers.c) so the 5_8 and 5_9
 * programs share one implementation.  The worker bodies keep the original
 * deterministic LCG streams and the same byte-for-byte hammer pattern; only
 * the timing primitives are imported from the shared headers.
 *
 * Workers are created JOINABLE, never detached.  Buffers are freed only after
 * a confirmed join, so a worker that fails to join keeps its buffer instead of
 * racing a live thread.
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "workers.h"

#include "custody.h"
#include "run_config.h"
#include "rdtsc.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define WORKER_ALIGN ((size_t)CAT_CAS_CACHE_LINE)
#define WORKER_MB (1024u * 1024u)

/* --- Cache hammer worker: perturb the borrowed buffer in place. --- */
static void *cache_hammer_worker(void *arg) {
    worker_state_t *ws = (worker_state_t *)arg;
    volatile uint64_t *buf;
    size_t num_words;
    size_t stride_words;
    uint64_t seed;
    size_t pos = 0u;

    if (ws == NULL) {
        return NULL;
    }

    /* Re-assert placement from inside the thread; failure is non-fatal. */
    (void)pin_to_core(ws->core_id);

    buf = (volatile uint64_t *)ws->buffer;
    if (buf == NULL || ws->buffer_size < sizeof(uint64_t)) {
        return NULL;
    }

    num_words = ws->buffer_size / sizeof(uint64_t);
    stride_words = (size_t)ws->stride / sizeof(uint64_t);
    if (stride_words < 1u) {
        stride_words = 1u;
    }
    seed = ws->seed;

    while (atomic_load(&ws->stop) == 0) {
        size_t i;

        for (i = 0u; i < num_words; i += stride_words) {
            uint64_t val;
            uint64_t next;

            pos = (pos + stride_words) % num_words;
            val = buf[pos];
            next = lcg_next(&seed);
            val ^= next;
            val = (val << 13) | (val >> 51);
            buf[pos] = val;
        }
    }
    return NULL;
}

/* --- Integer churn worker: ALU only, no memory traffic. --- */
static void *integer_churn_worker(void *arg) {
    worker_state_t *ws = (worker_state_t *)arg;
    uint64_t seed;
    uint64_t a;
    uint64_t b;
    uint64_t c;
    uint64_t d;

    if (ws == NULL) {
        return NULL;
    }

    (void)pin_to_core(ws->core_id);

    seed = ws->seed;
    a = lcg_next(&seed);
    b = lcg_next(&seed);
    c = lcg_next(&seed);
    d = lcg_next(&seed);

    while (atomic_load(&ws->stop) == 0) {
        a ^= lcg_next(&seed);
        b = (b << 17) | (b >> 47);
        c *= 0x9E3779B97F4A7C15ULL;
        d ^= (a + b + c);
        a = (a << 7) | (a >> 57);
        b ^= d;
        c += a;
        d = (d << 23) | (d >> 41);
    }
    return NULL;
}

static void *worker_free_buffer(worker_state_t *ws) {
    if (ws->buffer != NULL) {
        free(ws->buffer);
        ws->buffer = NULL;
    }
    return NULL;
}

int worker_start(worker_state_t *ws, int id, int core, worker_mode_t mode,
                 size_t buffer_size, int stride) {
    void *(*routine)(void *) = NULL;
    int needs_buffer;

    if (ws == NULL) {
        return -1;
    }

    memset(ws, 0, sizeof(*ws));
    ws->worker_id = id;
    ws->core_id = core;
    ws->mode = mode;
    ws->buffer_size = buffer_size;
    ws->stride = (stride > 0) ? stride : WORKER_STRIDE_DEFAULT;
    ws->start_ok = 0;
    ws->join_ok = 0;
    ws->mlock_used = 0;
    ws->seed = ((uint64_t)(uint32_t)id * 131071u) +
               ((uint64_t)(uint32_t)core * 65521u) +
               ((uint64_t)(uint32_t)mode * 65537u) + 1u;
    atomic_init(&ws->stop, 0);

    if (core < 0 || core >= CAT_CAS_MAX_CORES) {
        fprintf(stderr, "worker %d: invalid core %d\n", id, core);
        return -1;
    }

    switch (mode) {
    case WORKER_MODE_CACHE_HAMMER:
        routine = cache_hammer_worker;
        break;
    case WORKER_MODE_INTEGER_CHURN:
        routine = integer_churn_worker;
        break;
    case WORKER_MODE_THERMAL:
        /* Thermal saturation is integer churn: no memory traffic. */
        routine = integer_churn_worker;
        break;
    case WORKER_MODE_MIXED:
        routine = ((id % 2) == 0) ? cache_hammer_worker : integer_churn_worker;
        break;
    default:
        fprintf(stderr, "worker %d: invalid mode %d\n", id, (int)mode);
        return -1;
    }

    needs_buffer = (routine == cache_hammer_worker) ? 1 : 0;
    if (needs_buffer) {
        size_t try_sizes[4];
        size_t n_tries = 0u;
        size_t first = (buffer_size > 0u) ? buffer_size
                                          : (size_t)WORKER_BUFFER_DEFAULT;
        size_t t;

        try_sizes[n_tries++] = first;
        if (first != (size_t)WORKER_BUFFER_DEFAULT) {
            try_sizes[n_tries++] = (size_t)WORKER_BUFFER_DEFAULT;
        }
        try_sizes[n_tries++] = (size_t)WORKER_BUFFER_FALLBACK_8;
        try_sizes[n_tries++] = (size_t)WORKER_BUFFER_FALLBACK_4;

        for (t = 0u; t < n_tries; t++) {
            ws->buffer = (uint64_t *)aligned_alloc_touched(try_sizes[t],
                                                           WORKER_ALIGN);
            if (ws->buffer != NULL) {
                ws->buffer_size = try_sizes[t];
                ws->buffer_mb_actual = try_sizes[t] / WORKER_MB;
                break;
            }
        }
        if (ws->buffer == NULL) {
            fprintf(stderr, "worker %d: all buffer allocation attempts failed\n",
                    id);
            return -1;
        }
    }

    if (pthread_create(&ws->thread, NULL, routine, ws) != 0) {
        perror("pthread_create worker");
        (void)worker_free_buffer(ws);
        return -1;
    }

    ws->start_ok = 1;
    return 0;
}

void worker_stop_all(worker_state_t *workers, int count) {
    int i;

    if (workers == NULL || count <= 0) {
        return;
    }
    for (i = 0; i < count; i++) {
        if (workers[i].start_ok) {
            atomic_store(&workers[i].stop, 1);
        }
    }
}

int worker_join_all(worker_state_t *workers, int count) {
    int failed_joins = 0;
    int i;

    if (workers == NULL || count <= 0) {
        return 0;
    }

    for (i = 0; i < count; i++) {
        struct timespec deadline;
        void *retval = NULL;
        int rc;

        if (!workers[i].start_ok) {
            continue;
        }

        if (clock_gettime(CLOCK_REALTIME, &deadline) != 0) {
            deadline.tv_sec = 2;
            deadline.tv_nsec = 0;
        } else {
            deadline.tv_sec += 2;
        }

        rc = pthread_timedjoin_np(workers[i].thread, &retval, &deadline);
        if (rc == 0) {
            workers[i].join_ok = 1;
            (void)worker_free_buffer(&workers[i]);
        } else {
            workers[i].join_ok = 0;
            failed_joins++;
            fprintf(stderr,
                    "worker %d: join failed (rc=%d, %s); buffer retained\n",
                    i, rc, (rc == ETIMEDOUT) ? "timeout" : "error");
        }
    }
    return failed_joins;
}
