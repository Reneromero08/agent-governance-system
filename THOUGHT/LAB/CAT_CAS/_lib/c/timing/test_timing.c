#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "rdtsc.h"
#include "run_config.h"
#include "custody.h"
#include "lockin.h"
#include "workers.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

static void fail(const char *message) {
    fprintf(stderr, "FAIL: %s\n", message);
    g_failures++;
}

static void check_int(const char *name, int got, int want) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s: got %d, want %d\n", name, got, want);
        g_failures++;
    }
}

static void check_u64(const char *name, uint64_t got, uint64_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s: got 0x%016llx, want 0x%016llx\n",
                name, (unsigned long long)got, (unsigned long long)want);
        g_failures++;
    }
}

static void check_double(const char *name, double got, double want, double tol) {
    if (!(fabs(got - want) <= tol)) {
        fprintf(stderr, "FAIL: %s: got %.12f, want %.12f (tol %.12f)\n",
                name, got, want, tol);
        g_failures++;
    }
}

static void check_string(const char *name, const char *got, const char *want) {
    if (strcmp(got, want) != 0) {
        fprintf(stderr, "FAIL: %s: got \"%s\", want \"%s\"\n",
                name, got, want);
        g_failures++;
    }
}

static void test_rdtsc(void) {
    uint64_t start = rdtsc_start();
    volatile uint64_t work = 0;
    uint64_t end;
    int i;

    for (i = 0; i < 100000; i++) {
        work += (uint64_t)((i * 3) + 1);
    }
    end = rdtsc_end();

    check_int("rdtsc end is not before start", (int)(end >= start), 1);
    (void)work;
}

static void test_fnv1a(void) {
    const uint8_t empty[] = "";
    const uint8_t foobar[] = "foobar";

    check_u64("fnv1a_64 empty", fnv1a_64(empty, 0),
              0xcbf29ce484222325ULL);
    check_u64("fnv1a_64 foobar", fnv1a_64(foobar, 6),
              0x85944171f73967e8ULL);
}

static void test_lcg(void) {
    uint64_t a = 0x0123456789abcdefULL;
    uint64_t b = a;
    int i;

    for (i = 0; i < 1000; i++) {
        uint64_t va = lcg_next(&a);
        uint64_t vb = lcg_next(&b);

        if (va != vb) {
            check_u64("lcg_next deterministic value", va, vb);
            return;
        }
    }
    check_u64("lcg_next deterministic state", a, b);
}

static void test_run_config(void) {
    run_config_t cfg58;
    run_config_t cfg59;

    run_config_init_defaults(&cfg58, 100000, 0);
    run_config_init_defaults(&cfg59, 50000, 1);

    check_int("5_8 iterations", cfg58.iterations, 100000);
    check_int("5_8 randomize_order", cfg58.randomize_order, 0);
    check_int("5_9 iterations", cfg59.iterations, 50000);
    check_int("5_9 randomize_order", cfg59.randomize_order, 1);

    check_int("default measurement_core", cfg58.measurement_core, 3);
    check_int("default tape_size", cfg58.tape_size, 256);
    check_int("default window_size", cfg58.window_size, 256);
    check_int("default worker_mode", (int)cfg58.worker_mode,
              (int)WORKER_MODE_NONE);
    check_int("default worker_placement", (int)cfg58.worker_placement,
              (int)PLACEMENT_NO_WORKERS);
    check_int("default worker_count", cfg58.worker_count, 0);
    check_int("default control_mode", (int)cfg58.control_mode,
              (int)CONTROL_EMPTY_TIMING);
    check_string("default output_dir", cfg58.output_dir, ".");
    check_string("default freq_label", cfg58.freq_label, "nominal");
    check_string("default vid_label", cfg58.vid_label, "unknown");
    check_double("default measured_vcore", cfg58.measured_vcore, 0.0, 0.0);
    check_int("default timing_mode", cfg58.timing_mode, 1);

    check_int("5_9 measurement_core", cfg59.measurement_core, 3);
    check_int("5_9 tape_size", cfg59.tape_size, 256);
    check_int("5_9 window_size", cfg59.window_size, 256);

    check_int("5_8 stress disabled", cfg58.stress.enabled, 0);
    check_int("5_9 stress disabled by default", cfg59.stress.enabled, 0);
    check_double("stress temp_limit", cfg58.stress.temp_limit, 65.0, 0.0);
}

static void test_lockin(void) {
    enum { LOCKIN_N = 2001 };
    uint64_t t[LOCKIN_N];
    double x[LOCKIN_N];
    const double tsc_hz = 3.0e9;
    const double sample_rate_hz = 20000.0;
    const double signal_hz = 200.0;
    const double amplitude = 2.5;
    const uint64_t t0 = 1000000000ULL;
    double out_i = 0.0;
    double out_q = 0.0;
    double out_mag = 0.0;
    int i;

    for (i = 0; i < LOCKIN_N; i++) {
        double offset_ticks = ((double)i * tsc_hz) / sample_rate_hz;
        double seconds;

        t[i] = t0 + (uint64_t)offset_ticks;
        seconds = ((double)t[i] - (double)t0) / tsc_hz;
        x[i] = (amplitude * cos(2.0 * CAT_CAS_PI * signal_hz * seconds)) + 0.75;
    }

    lockin_demod(t, x, LOCKIN_N, signal_hz, t0, tsc_hz,
                 &out_i, &out_q, &out_mag);

    check_double("lockin magnitude", out_mag, amplitude, 0.05);
    check_double("lockin in-phase", out_i, amplitude, 0.05);
    check_double("lockin quadrature", out_q, 0.0, 0.05);
    /* Verify DC mean-removal rejects large +1000.0 DC offset on non-integer cycles */
    for (i = 0; i < LOCKIN_N - 17; i++) {
        double seconds = ((double)t[i] - (double)t0) / tsc_hz;
        x[i] = (amplitude * cos(2.0 * CAT_CAS_PI * signal_hz * seconds)) + 1000.0;
    }
    lockin_demod(t, x, LOCKIN_N - 17, signal_hz, t0, tsc_hz,
                 &out_i, &out_q, &out_mag);
    check_double("lockin DC-offset magnitude", out_mag, amplitude, 0.05);
}

static void test_workers_link(void) {
    worker_state_t empty_workers[1];
    memset(empty_workers, 0, sizeof(empty_workers));
    worker_stop_all(empty_workers, 0);
    worker_join_all(empty_workers, 0);
}

static void test_custody(void) {
    const size_t len = 4096;
    uint8_t *buf = (uint8_t *)aligned_alloc_touched(len, 64);
    uint64_t expected;
    size_t i;

    if (buf == NULL) {
        fail("aligned_alloc_touched returned NULL");
        return;
    }

    for (i = 0; i < len; i++) {
        buf[i] = (uint8_t)((i * 37u) + 11u);
    }

    expected = fnv1a_64(buf, len);
    check_int("custody unmodified buffer",
              custody_verify_buffer(buf, len, expected), 1);

    buf[123] ^= 0x01u;
    check_int("custody one-bit flip",
              custody_verify_buffer(buf, len, expected), 0);

    free(buf);
}

int main(void) {
    test_rdtsc();
    test_fnv1a();
    test_lcg();
    test_run_config();
    test_lockin();
    test_workers_link();
    test_custody();

    if (g_failures != 0) {
        fprintf(stderr, "%d timing test(s) failed\n", g_failures);
        return 1;
    }

    puts("ALL_TIMING_TESTS_PASS");
    return 0;
}
