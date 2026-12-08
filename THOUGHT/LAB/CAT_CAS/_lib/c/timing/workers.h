#ifndef CAT_CAS_TIMING_WORKERS_H
#define CAT_CAS_TIMING_WORKERS_H

#include "run_config.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#define WORKER_BUFFER_DEFAULT (20 * 1024 * 1024)
#define WORKER_BUFFER_FALLBACK_8 (8 * 1024 * 1024)
#define WORKER_BUFFER_FALLBACK_4 (4 * 1024 * 1024)
#define WORKER_STRIDE_DEFAULT 64

typedef struct {
    atomic_int stop;
    pthread_t thread;
    int core_id;
    int worker_id;
    int start_ok;
    int join_ok;
    worker_mode_t mode;
    size_t buffer_size;
    size_t buffer_mb_actual;
    int stride;
    uint64_t *buffer;
    uint64_t seed;
    int mlock_used;
} worker_state_t;

int worker_start(worker_state_t *ws, int id, int core, worker_mode_t mode,
                 size_t buffer_size, int stride);
void worker_stop_all(worker_state_t *workers, int count);
int worker_join_all(worker_state_t *workers, int count);

#endif /* CAT_CAS_TIMING_WORKERS_H */
