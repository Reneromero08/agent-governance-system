#ifndef CAT_CAS_TIMING_RUN_CONFIG_H
#define CAT_CAS_TIMING_RUN_CONFIG_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define CAT_CAS_MAX_TAPE_SIZE 32768
#define CAT_CAS_MAX_WORKERS 16
#define CAT_CAS_CACHE_LINE 64
#define CAT_CAS_MAX_CORES 64

typedef enum {
    WORKER_MODE_NONE = 0,
    WORKER_MODE_CACHE_HAMMER,
    WORKER_MODE_INTEGER_CHURN,
    WORKER_MODE_MIXED,
    WORKER_MODE_THERMAL
} worker_mode_t;

typedef enum {
    PLACEMENT_OFFCORE = 0,
    PLACEMENT_SAME_L3,
    PLACEMENT_SAME_CORE,
    PLACEMENT_NO_WORKERS
} worker_placement_t;

typedef enum {
    CONTROL_EMPTY_TIMING = 0,
    CONTROL_NOP_LOOP,
    CONTROL_IRREVERSIBLE,
    CONTROL_READ_ONLY,
    CONTROL_SHUFFLED,
    CONTROL_SYNTHETIC_CLOUD,
    CONTROL_TRIAL_ORDER,
    CONTROL_MIGRATION_AUDIT
} control_type_t;

/*
 * Optional 5_9 stress-ladder state.  The shared 5_8 default leaves this
 * disabled; a 5_9 harness that needs the ladder enables it after calling
 * run_config_init_defaults().  The shared timing core itself remains
 * math-free because only this struct carries floating-point state.
 */
typedef struct {
    int enabled;
    int stress_id;
    char stress_label[64];
    int stress_level;
    double temp_limit;
} stress_policy_t;

typedef struct {
    char run_id[128];
    char output_dir[512];
    int measurement_core;
    int tape_size;
    int window_size;
    int iterations;
    int randomize_order;
    worker_mode_t worker_mode;
    worker_placement_t worker_placement;
    int worker_count;
    int worker_cores[CAT_CAS_MAX_WORKERS];
    control_type_t control_mode;
    char freq_label[64];
    char vid_label[64];
    double measured_vcore;
    int timing_mode;  /* 1 = RDTSCP, 2 = CLOCK_MONOTONIC_RAW */
    stress_policy_t stress;
} run_config_t;

typedef struct {
    int trial_id;
    int trial_order;
    int iteration_index;
    uint64_t rdtsc_cycles_raw;
    uint64_t rdtsc_cycles_corrected;
    uint64_t clock_ns;
    int restore_ok;
    int timing_mode;
    uint64_t initial_checksum;
    uint64_t final_checksum;
    int hash_match;
} trial_row_t;

typedef struct {
    int trial_count;
    int restore_pass_count;
    uint64_t rdtsc_overhead_cycles;
    uint64_t nop_loop_cycles;
    uint64_t catalytic_loop_cycles;
    uint64_t total_raw_cycles_min;
    uint64_t total_raw_cycles_max;
    double total_raw_cycles_mean;
    double total_raw_cycles_std;
} telemetry_t;

static inline void cat_cas_copy_string(char *dst, size_t dst_size, const char *src) {
    size_t i;

    if (dst_size == 0) {
        return;
    }
    if (src == NULL) {
        dst[0] = '\0';
        return;
    }
    for (i = 0; (i + 1) < dst_size && src[i] != '\0'; i++) {
        dst[i] = src[i];
    }
    dst[i] = '\0';
}

static inline void run_config_init_defaults(run_config_t *cfg, int iterations,
                                            int randomize_order) {
    if (cfg == NULL) {
        return;
    }

    memset(cfg, 0, sizeof(*cfg));

    cat_cas_copy_string(cfg->run_id, sizeof(cfg->run_id), "default");
    cat_cas_copy_string(cfg->output_dir, sizeof(cfg->output_dir), ".");
    cfg->measurement_core = 3;
    cfg->tape_size = 256;
    cfg->window_size = 256;
    cfg->iterations = iterations;
    cfg->randomize_order = randomize_order ? 1 : 0;
    cfg->worker_mode = WORKER_MODE_NONE;
    cfg->worker_placement = PLACEMENT_NO_WORKERS;
    cfg->worker_count = 0;
    cfg->control_mode = CONTROL_EMPTY_TIMING;
    cat_cas_copy_string(cfg->freq_label, sizeof(cfg->freq_label), "nominal");
    cat_cas_copy_string(cfg->vid_label, sizeof(cfg->vid_label), "unknown");
    cfg->measured_vcore = 0.0;
    cfg->timing_mode = 1;

    cfg->stress.enabled = 0;
    cfg->stress.stress_id = 0;
    cfg->stress.stress_level = 0;
    cfg->stress.temp_limit = 65.0;
}

#endif /* CAT_CAS_TIMING_RUN_CONFIG_H */
