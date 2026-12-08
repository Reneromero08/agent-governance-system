/*
 * dual_lane.c -- unified parameterized C11 dual-lane lock-in harness.
 *
 * Consolidates the historical dual-lane variants (no_sender, public,
 * same_candidate, dummy, lane_swap, off_tone, hidden_positive) into one
 * self-contained harness. The headless self-test uses deterministic
 * synthetic timestamps and Hann-windowed lock-in demodulation, so it needs
 * neither /sys/class/hwmon nor sched_setaffinity privileges.
 *
 * Build:
 *   gcc -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -O2 -pthread \
 *       dual_lane.c -o dual_lane -lm
 *
 * Self-test:
 *   ./dual_lane --self-test
 */

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <unistd.h>
#include <sched.h>
#include <pthread.h>
#include <math.h>
#include <dirent.h>
#include <stdatomic.h>
#include <time.h>
#include <errno.h>

#define DUAL_LANE_PI 3.14159265358979323846
#define DUAL_LANE_MAX_SAMPLES 8192
#define DUAL_LANE_MAX_OPS 4096
#define DUAL_LANE_MODE_COUNT 7

typedef struct {
    const char *mode;
    int n_bits;
    int trials;
    uint64_t seed;
    double drive_hz;
    double slot_s;
    const char *csv_path;
    int self_test;
    int sender_cpu;
    int receiver_cpu;
    int read_hz;
    int chain_len;
} dl_config;

static const char *const dl_modes[DUAL_LANE_MODE_COUNT] = {
    "no_sender",
    "public",
    "same_candidate",
    "dummy",
    "lane_swap",
    "off_tone",
    "hidden_positive"
};

static uint64_t dl_rng_state = 1ULL;

static uint64_t dl_rng_next(void)
{
    uint64_t x = dl_rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    dl_rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static int dl_rng_int(int n)
{
    if (n <= 1) {
        return 0;
    }
    return (int)(dl_rng_next() % (uint64_t)n);
}

static double dl_rng_unit(void)
{
    return (double)(dl_rng_next() >> 11) * (1.0 / 9007199254740992.0);
}

/*
 * Hann-windowed single-bin lock-in demodulator. Timestamps are seconds.
 * On return I and Q are the in-phase and quadrature amplitudes and mag is
 * sqrt(I*I + Q*Q).
 */
static void lockin_demod(const double *t, const double *x, int n,
                         double f, double t0,
                         double *out_i, double *out_q, double *out_mag)
{
    double mean = 0.0;
    double ii = 0.0;
    double qq = 0.0;
    double ws = 0.0;
    int i;

    if (n < 4) {
        *out_i = 0.0;
        *out_q = 0.0;
        *out_mag = 0.0;
        return;
    }

    for (i = 0; i < n; i++) {
        mean += x[i];
    }
    mean /= (double)n;

    for (i = 0; i < n; i++) {
        double w = 0.5 * (1.0 - cos(2.0 * DUAL_LANE_PI * (double)i /
                                    (double)(n - 1)));
        double dt = t[i] - t0;
        double ph = 2.0 * DUAL_LANE_PI * f * dt;
        double v = (x[i] - mean) * w;
        ii += v * cos(ph);
        qq += v * sin(ph);
        ws += w;
    }

    if (ws <= 0.0) {
        ws = 1.0;
    }
    *out_i = 2.0 * ii / ws;
    *out_q = 2.0 * qq / ws;
    *out_mag = sqrt((*out_i) * (*out_i) + (*out_q) * (*out_q));
}

/*
 * Deterministic candidate-dependent lane gain. Both lanes see a carrier of
 * unit amplitude; only the gain differs when their candidates differ.
 */
static double dl_lane_gain(int cand, int n_mod)
{
    double denom = (n_mod > 1) ? (double)(n_mod - 1) : 1.0;
    double x = (double)cand / denom;
    return 1.0 + 0.2 * (x - 0.5);
}

/*
 * Synthesize one lane. The carrier is at cfg->drive_hz for every mode
 * except off_tone, which uses a 311 Hz carrier while the demodulator still
 * runs at cfg->drive_hz. no_sender has zero carrier amplitude.
 */
static int dl_simulate_lane(const char *mode, int cand, const dl_config *cfg,
                            double *t, double *x, int max_samples)
{
    int n = (int)(cfg->slot_s * (double)cfg->read_hz);
    double carrier_hz = cfg->drive_hz;
    double amp = 1.0;
    double gain;
    int i;

    if (n < 16) {
        n = 16;
    }
    if (n > max_samples) {
        n = max_samples;
    }

    if (strcmp(mode, "no_sender") == 0) {
        amp = 0.0;
    } else if (strcmp(mode, "hidden_positive") == 0) {
        /* 5x drive-amplitude liveness control (measures detector gain, NOT hidden-d read) */
        amp = 5.0;
    } else if (strcmp(mode, "off_tone") == 0) {
        carrier_hz = cfg->drive_hz * 1.555;
    }

    gain = dl_lane_gain(cand, 1 << cfg->n_bits);

    for (i = 0; i < n; i++) {
        double tt = (double)i / (double)cfg->read_hz;
        double noise = 0.01 * (dl_rng_unit() * 2.0 - 1.0);
        double s = amp * gain * sin(2.0 * DUAL_LANE_PI * carrier_hz * tt);
        t[i] = tt;
        x[i] = s + noise;
    }
    return n;
}

/*
 * Measure both lanes for one synthetic trial. same_candidate and dummy use
 * an identical signal on both lanes, which makes the differential exactly
 * zero.
 */
static void dl_measure_synthetic(const char *mode, int cand_a, int cand_b,
                                 const dl_config *cfg,
                                 double *out_m0, double *out_m1,
                                 double *out_diff)
{
    double ta[DUAL_LANE_MAX_SAMPLES];
    double xa[DUAL_LANE_MAX_SAMPLES];
    double tb[DUAL_LANE_MAX_SAMPLES];
    double xb[DUAL_LANE_MAX_SAMPLES];
    double i0 = 0.0;
    double q0 = 0.0;
    double i1 = 0.0;
    double q1 = 0.0;
    double m0 = 0.0;
    double m1 = 0.0;
    int na;
    int nb;

    na = dl_simulate_lane(mode, cand_a, cfg, ta, xa,
                          DUAL_LANE_MAX_SAMPLES);

    if (strcmp(mode, "same_candidate") == 0 ||
        strcmp(mode, "dummy") == 0) {
        memcpy(tb, ta, (size_t)na * sizeof(double));
        memcpy(xb, xa, (size_t)na * sizeof(double));
        nb = na;
    } else {
        nb = dl_simulate_lane(mode, cand_b, cfg, tb, xb,
                              DUAL_LANE_MAX_SAMPLES);
    }

    lockin_demod(ta, xa, na, cfg->drive_hz, 0.0, &i0, &q0, &m0);
    lockin_demod(tb, xb, nb, cfg->drive_hz, 0.0, &i1, &q1, &m1);

    *out_m0 = m0;
    *out_m1 = m1;
    *out_diff = fabs(m0 - m1);
}

static int dl_self_test(const dl_config *base)
{
    dl_config cfg = *base;
    const int n_mod = 1 << 8;
    const int cand_a = n_mod / 4;
    const int cand_b = n_mod - cand_a;
    double pub0 = 0.0;
    double pub1 = 0.0;
    double m0 = 0.0;
    double m1 = 0.0;
    double diff = 0.0;
    int failures = 0;

    cfg.n_bits = 8;
    cfg.trials = 1;
    cfg.drive_hz = 200.0;
    cfg.slot_s = 0.4;
    cfg.read_hz = 4000;
    cfg.seed = 42;

    dl_rng_state = cfg.seed | 1ULL;
    dl_measure_synthetic("public", cand_a, cand_b, &cfg,
                         &pub0, &pub1, &diff);
    printf("self-test public        lane0=%.6f lane1=%.6f diff=%.6f\n",
           pub0, pub1, diff);
    if (!(pub0 > 0.8)) {
        fprintf(stderr, "FAIL public lane0 %.6f <= 0.8\n", pub0);
        failures++;
    }
    if (!(pub1 > 0.8)) {
        fprintf(stderr, "FAIL public lane1 %.6f <= 0.8\n", pub1);
        failures++;
    }

    dl_rng_state = cfg.seed | 1ULL;
    dl_measure_synthetic("no_sender", cand_a, cand_b, &cfg,
                         &m0, &m1, &diff);
    printf("self-test no_sender     lane0=%.6f lane1=%.6f diff=%.6f\n",
           m0, m1, diff);
    if (!(m0 < 0.05)) {
        fprintf(stderr, "FAIL no_sender lane0 %.6f >= 0.05\n", m0);
        failures++;
    }
    if (!(m1 < 0.05)) {
        fprintf(stderr, "FAIL no_sender lane1 %.6f >= 0.05\n", m1);
        failures++;
    }
    if (!(pub0 > m0 * 10.0 && pub1 > m1 * 10.0)) {
        fprintf(stderr, "FAIL SNR public/no_sender not above 10x\n");
        failures++;
    }

    dl_rng_state = cfg.seed | 1ULL;
    dl_measure_synthetic("hidden_positive", cand_a, cand_b, &cfg,
                         &m0, &m1, &diff);
    printf("self-test hidden_positive lane0=%.6f lane1=%.6f diff=%.6f\n",
           m0, m1, diff);
    if (!(m0 > pub0)) {
        fprintf(stderr, "FAIL hidden_positive lane0 %.6f <= public %.6f\n",
                m0, pub0);
        failures++;
    }
    if (!(m1 > pub1)) {
        fprintf(stderr, "FAIL hidden_positive lane1 %.6f <= public %.6f\n",
                m1, pub1);
        failures++;
    }

    dl_rng_state = cfg.seed | 1ULL;
    dl_measure_synthetic("off_tone", cand_a, cand_b, &cfg,
                         &m0, &m1, &diff);
    printf("self-test off_tone      lane0=%.6f lane1=%.6f diff=%.6f\n",
           m0, m1, diff);
    if (!(m0 < 0.1)) {
        fprintf(stderr, "FAIL off_tone lane0 %.6f >= 0.1\n", m0);
        failures++;
    }
    if (!(m1 < 0.1)) {
        fprintf(stderr, "FAIL off_tone lane1 %.6f >= 0.1\n", m1);
        failures++;
    }

    dl_rng_state = cfg.seed | 1ULL;
    dl_measure_synthetic("same_candidate", cand_a, cand_b, &cfg,
                         &m0, &m1, &diff);
    printf("self-test same_candidate lane0=%.6f lane1=%.6f diff=%.6f\n",
           m0, m1, diff);
    if (!(diff < 1e-9)) {
        fprintf(stderr, "FAIL same_candidate differential %.12f\n", diff);
        failures++;
    }

    dl_rng_state = cfg.seed | 1ULL;
    dl_measure_synthetic("dummy", 42, 42, &cfg,
                         &m0, &m1, &diff);
    printf("self-test dummy         lane0=%.6f lane1=%.6f diff=%.6f\n",
           m0, m1, diff);
    if (!(diff < 1e-9)) {
        fprintf(stderr, "FAIL dummy differential %.12f\n", diff);
        failures++;
    }

    dl_rng_state = cfg.seed | 1ULL;
    dl_measure_synthetic("lane_swap", cand_a, cand_b, &cfg,
                         &m0, &m1, &diff);
    printf("self-test lane_swap     lane0=%.6f lane1=%.6f diff=%.6f\n",
           m0, m1, diff);
    if (!(diff > 0.05)) {
        fprintf(stderr, "FAIL lane_swap differential %.6f <= 0.05\n", diff);
        failures++;
    }

    if (failures != 0) {
        fprintf(stderr, "DUAL_LANE_SELF_TEST_FAIL failures=%d\n", failures);
        return 1;
    }
    puts("DUAL_LANE_SELF_TEST_PASS");
    return 0;
}

static double dl_now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int dl_clamp_cpu(int core)
{
    if (core < 0) {
        return 0;
    }
    if (core >= CPU_SETSIZE) {
        return CPU_SETSIZE - 1;
    }
    return core;
}

static void dl_pin_core(int core)
{
    cpu_set_t set;
    int c = dl_clamp_cpu(core);

    CPU_ZERO(&set);
    CPU_SET(c, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
}

static char dl_k10_path[512];

static int dl_find_k10(void)
{
    DIR *dir;
    struct dirent *ent;

    dir = opendir("/sys/class/hwmon");
    if (dir == NULL) {
        return -1;
    }
    while ((ent = readdir(dir)) != NULL) {
        char name_path[512];
        char buf[64];
        FILE *f;

        if (strncmp(ent->d_name, "hwmon", 5) != 0) {
            continue;
        }
        snprintf(name_path, sizeof(name_path),
                 "/sys/class/hwmon/%s/name", ent->d_name);
        f = fopen(name_path, "r");
        if (f == NULL) {
            continue;
        }
        if (fgets(buf, sizeof(buf), f) != NULL) {
            size_t len = strlen(buf);
            while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
                buf[--len] = '\0';
            }
            if (strcmp(buf, "k10temp") == 0) {
                snprintf(dl_k10_path, sizeof(dl_k10_path),
                         "/sys/class/hwmon/%s/temp1_input", ent->d_name);
                fclose(f);
                closedir(dir);
                return 0;
            }
        }
        fclose(f);
    }
    closedir(dir);
    return -1;
}

static double dl_k10_c(void)
{
    FILE *f;
    long milli = -999000;

    if (dl_k10_path[0] == '\0') {
        return -999.0;
    }
    f = fopen(dl_k10_path, "r");
    if (f == NULL) {
        return -999.0;
    }
    if (fscanf(f, "%ld", &milli) != 1) {
        milli = -999000;
    }
    fclose(f);
    return (double)milli / 1000.0;
}

typedef struct {
    atomic_int stop;
    atomic_int started;
    int core;
    double half_period;
    int chain_len;
    int n_mod;
    const int *ops;
    int nops;
} dl_drive_ctx;

typedef struct {
    atomic_int go;
    int core;
    int read_hz;
    double duration;
    int count;
    double t[DUAL_LANE_MAX_SAMPLES];
    double x[DUAL_LANE_MAX_SAMPLES];
} dl_rx_ctx;

static void *dl_drive_loop(void *arg)
{
    dl_drive_ctx *d = (dl_drive_ctx *)arg;
    volatile uint64_t acc = 0x9E3779B97F4A7C15ULL;
    double start;
    int oi = 0;

    dl_pin_core(d->core);
    atomic_store(&d->started, 1);
    start = dl_now_s();

    while (!atomic_load(&d->stop)) {
        double elapsed = dl_now_s() - start;
        long half = (long)floor(elapsed / d->half_period);
        int on = ((half & 1L) == 0);

        if (on && d->nops > 0) {
            int v = d->ops[oi];
            int r;
            oi++;
            if (oi >= d->nops) {
                oi = 0;
            }
            for (r = 0; r < d->chain_len; r++) {
                acc = acc * (uint64_t)(v + 1) + (uint64_t)d->n_mod;
                acc ^= acc >> 27;
            }
        } else {
            acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
            __asm__ volatile("pause");
        }
    }
    __asm__ volatile("" : : "r"(acc));
    return NULL;
}

static void *dl_rx_loop(void *arg)
{
    dl_rx_ctx *rx = (dl_rx_ctx *)arg;
    volatile uint64_t acc = 0x9E3779B97F4A7C15ULL;
    double start;
    double period;
    double next;
    int i = 0;
    int k;

    dl_pin_core(rx->core);
    while (!atomic_load(&rx->go)) {
        __asm__ volatile("pause");
    }

    start = dl_now_s();
    period = 1.0 / (double)rx->read_hz;
    next = start;

    while (i < DUAL_LANE_MAX_SAMPLES) {
        double t0 = dl_now_s();
        double t1;
        if (t0 - start >= rx->duration) {
            break;
        }
        for (k = 0; k < 64; k++) {
            acc = acc * 6364136223846793005ULL + 1442695040888963407ULL;
        }
        t1 = dl_now_s();
        rx->t[i] = t1 - start;
        rx->x[i] = (t1 - t0) * 1e6;
        i++;
        next += period;
        while (dl_now_s() < next) {
            __asm__ volatile("pause");
        }
    }
    rx->count = i;
    __asm__ volatile("" : : "r"(acc));
    return NULL;
}

static void dl_run_lane(const char *mode, const int *ops, int nops, int n_mod,
                        double amp, const dl_config *cfg, double *out_mag)
{
    dl_rx_ctx *rx;
    dl_drive_ctx *dv;
    pthread_t rx_thread;
    pthread_t dv_thread;
    int have_rx = 0;
    int have_drive = 0;
    int scaled[DUAL_LANE_MAX_OPS];
    int ns = 0;
    int amp_i;
    int a;
    int j;
    double carrier_hz = cfg->drive_hz;
    double drive_start;
    double ii = 0.0;
    double qq = 0.0;
    double mm = 0.0;

    *out_mag = 0.0;
    rx = (dl_rx_ctx *)calloc(1, sizeof(*rx));
    if (rx == NULL) {
        return;
    }
    dv = (dl_drive_ctx *)calloc(1, sizeof(*dv));
    if (dv == NULL) {
        free(rx);
        return;
    }

    atomic_init(&rx->go, 0);
    rx->core = cfg->receiver_cpu;
    rx->read_hz = cfg->read_hz;
    rx->duration = cfg->slot_s;

    atomic_init(&dv->stop, 0);
    atomic_init(&dv->started, 0);
    dv->core = cfg->sender_cpu;
    dv->chain_len = cfg->chain_len;
    dv->n_mod = n_mod;

    if (strcmp(mode, "off_tone") == 0) {
        carrier_hz = cfg->drive_hz * 1.555;
    }
    dv->half_period = 0.5 / carrier_hz;

    amp_i = (int)(amp + 0.5);
    if (amp_i < 1) {
        amp_i = 1;
    }
    if (amp_i > 5) {
        amp_i = 5;
    }
    if (ops != NULL) {
        for (a = 0; a < amp_i; a++) {
            for (j = 0; j < nops && ns < DUAL_LANE_MAX_OPS; j++) {
                scaled[ns++] = (int)(((uint64_t)ops[j] *
                                      (uint64_t)(a + 1)) %
                                     (uint64_t)n_mod);
            }
        }
    }
    dv->ops = scaled;
    dv->nops = ns;

    if (strcmp(mode, "no_sender") != 0) {
        have_drive = (pthread_create(&dv_thread, NULL, dl_drive_loop, dv) == 0);
    }
    have_rx = (pthread_create(&rx_thread, NULL, dl_rx_loop, rx) == 0);

    if (have_drive) {
        drive_start = dl_now_s();
        while (!atomic_load(&dv->started) &&
               (dl_now_s() - drive_start) < 1.0) {
            __asm__ volatile("pause");
        }
    }
    atomic_store(&rx->go, 1);

    if (have_rx) {
        (void)pthread_join(rx_thread, NULL);
    }
    if (have_drive) {
        atomic_store(&dv->stop, 1);
        (void)pthread_join(dv_thread, NULL);
    }

    if (rx->count >= 4) {
        lockin_demod(rx->t, rx->x, rx->count, cfg->drive_hz, 0.0,
                     &ii, &qq, &mm);
    }
    *out_mag = mm;
    free(dv);
    free(rx);
}

static int dl_run_real(const dl_config *cfg)
{
    const int n_mod = 1 << cfg->n_bits;
    FILE *csv = NULL;
    int mi;
    int t;
    int j;

    if (cfg->csv_path != NULL) {
        csv = fopen(cfg->csv_path, "w");
        if (csv == NULL) {
            fprintf(stderr, "cannot open %s: %s\n",
                    cfg->csv_path, strerror(errno));
            return 2;
        }
        fprintf(csv, "trial,mode,lane,cand,lockin_mag,temp_c\n");
    }

    if (dl_find_k10() != 0) {
        fprintf(stderr, "warning: k10temp not found; "
                        "temperature veto disabled\n");
    }

    dl_rng_state = cfg->seed | 1ULL;
    printf("DUAL_LANE n=%d trials=%d drive=%.1fHz slot=%.3fs "
           "sender_cpu=%d receiver_cpu=%d\n",
           cfg->n_bits, cfg->trials, cfg->drive_hz, cfg->slot_s,
           cfg->sender_cpu, cfg->receiver_cpu);

    for (mi = 0; mi < DUAL_LANE_MODE_COUNT; mi++) {
        const char *mode = dl_modes[mi];

        if (strcmp(cfg->mode, "all") != 0 && strcmp(cfg->mode, mode) != 0) {
            continue;
        }
        printf("=== mode=%s ===\n", mode);

        for (t = 0; t < cfg->trials; t++) {
            int secret;
            int a;
            int na;
            int ops0[DUAL_LANE_MAX_OPS];
            int ops1[DUAL_LANE_MAX_OPS];
            int nops = 0;
            double amp = 1.0;
            double m0 = 0.0;
            double m1 = 0.0;
            double temp = dl_k10_c();

            if (temp > 68.0) {
                fprintf(stderr, "TEMP VETO trial %d temp=%.1f\n", t, temp);
                break;
            }

            secret = 1 + dl_rng_int(n_mod - 1);
            if (secret == n_mod / 2) {
                secret = (secret + 1) % n_mod;
            }
            a = (secret < n_mod - secret) ? secret : (n_mod - secret);
            na = (n_mod - a) % n_mod;

            for (j = 0; j < 256 && nops < DUAL_LANE_MAX_OPS; j++) {
                int k = dl_rng_int(n_mod);
                ops0[nops] = (int)(((long long)a * (long long)k) %
                                   (long long)n_mod);
                ops1[nops] = (int)(((long long)na * (long long)k) %
                                   (long long)n_mod);
                nops++;
            }

            if (strcmp(mode, "hidden_positive") == 0) {
                amp = 5.0;
            } else if (strcmp(mode, "same_candidate") == 0) {
                memcpy(ops1, ops0, (size_t)nops * sizeof(int));
            } else if (strcmp(mode, "dummy") == 0) {
                for (j = 0; j < nops; j++) {
                    ops0[j] = 42;
                    ops1[j] = 42;
                }
            } else if (strcmp(mode, "lane_swap") == 0) {
                for (j = 0; j < nops; j++) {
                    int tmp = ops0[j];
                    ops0[j] = ops1[j];
                    ops1[j] = tmp;
                }
            }

            if (strcmp(mode, "no_sender") == 0) {
                dl_run_lane(mode, NULL, 0, n_mod, 1.0, cfg, &m0);
                dl_run_lane(mode, NULL, 0, n_mod, 1.0, cfg, &m1);
            } else {
                dl_run_lane(mode, ops0, nops, n_mod, amp, cfg, &m0);
                dl_run_lane(mode, ops1, nops, n_mod, amp, cfg, &m1);
            }

            printf("mode=%-15s trial=%3d m0=%.6f m1=%.6f "
                   "diff=%.6f temp=%.1f\n",
                   mode, t, m0, m1, fabs(m0 - m1), temp);

            if (csv != NULL) {
                fprintf(csv, "%d,%s,0,%d,%.9f,%.1f\n",
                        t, mode, ops0[0], m0, temp);
                fprintf(csv, "%d,%s,1,%d,%.9f,%.1f\n",
                        t, mode, ops1[0], m1, temp);
            }
        }
    }

    if (csv != NULL) {
        fclose(csv);
    }
    return 0;
}

static int dl_mode_valid(const char *mode)
{
    int i;

    if (strcmp(mode, "all") == 0) {
        return 1;
    }
    for (i = 0; i < DUAL_LANE_MODE_COUNT; i++) {
        if (strcmp(mode, dl_modes[i]) == 0) {
            return 1;
        }
    }
    return 0;
}

static void dl_usage(const char *prog)
{
    printf("usage: %s [options]\n", prog);
    puts("  --mode <mode|all>  no_sender|public|same_candidate|dummy|"
         "lane_swap|off_tone|hidden_positive|all");
    puts("  --n <bits>         candidate width (default 8)");
    puts("  --trials <k>       trials per mode (default 42)");
    puts("  --seed <s>         RNG seed (default 42)");
    puts("  --drive-hz <f>     drive frequency (default 200)");
    puts("  --slot-s <sec>     slot duration (default 0.4)");
    puts("  --csv <path>       per-trial CSV output");
    puts("  --self-test        headless deterministic self-test");
}

static int dl_parse_args(int argc, char **argv, dl_config *cfg)
{
    int i;

    for (i = 1; i < argc; i++) {
        const char *arg = argv[i];

        if (strcmp(arg, "--self-test") == 0) {
            cfg->self_test = 1;
        } else if (strcmp(arg, "--mode") == 0 && i + 1 < argc) {
            cfg->mode = argv[++i];
        } else if (strcmp(arg, "--n") == 0 && i + 1 < argc) {
            cfg->n_bits = atoi(argv[++i]);
        } else if (strcmp(arg, "--trials") == 0 && i + 1 < argc) {
            cfg->trials = atoi(argv[++i]);
        } else if (strcmp(arg, "--seed") == 0 && i + 1 < argc) {
            cfg->seed = (uint64_t)strtoull(argv[++i], NULL, 10);
        } else if (strcmp(arg, "--drive-hz") == 0 && i + 1 < argc) {
            cfg->drive_hz = atof(argv[++i]);
        } else if (strcmp(arg, "--slot-s") == 0 && i + 1 < argc) {
            cfg->slot_s = atof(argv[++i]);
        } else if (strcmp(arg, "--csv") == 0 && i + 1 < argc) {
            cfg->csv_path = argv[++i];
        } else if (strcmp(arg, "--help") == 0 ||
                   strcmp(arg, "-h") == 0) {
            dl_usage(argv[0]);
            exit(0);
        } else {
            fprintf(stderr, "unknown argument: %s\n", arg);
            return -1;
        }
    }

    if (!dl_mode_valid(cfg->mode)) {
        fprintf(stderr, "invalid mode: %s\n", cfg->mode);
        return -1;
    }
    if (cfg->n_bits < 2 || cfg->n_bits > 24) {
        fprintf(stderr, "invalid --n: %d (expected 2..24)\n", cfg->n_bits);
        return -1;
    }
    if (cfg->trials < 1) {
        fprintf(stderr, "invalid --trials: %d\n", cfg->trials);
        return -1;
    }
    if (!(cfg->drive_hz > 0.0)) {
        fprintf(stderr, "invalid --drive-hz: %.3f\n", cfg->drive_hz);
        return -1;
    }
    if (!(cfg->slot_s > 0.0)) {
        fprintf(stderr, "invalid --slot-s: %.3f\n", cfg->slot_s);
        return -1;
    }
    if (cfg->read_hz < 16 || cfg->chain_len < 1) {
        fprintf(stderr, "invalid internal timing configuration\n");
        return -1;
    }
    return 0;
}

int main(int argc, char **argv)
{
    dl_config cfg;

    memset(&cfg, 0, sizeof(cfg));
    cfg.mode = "all";
    cfg.n_bits = 8;
    cfg.trials = 42;
    cfg.seed = 42;
    cfg.drive_hz = 200.0;
    cfg.slot_s = 0.4;
    cfg.csv_path = NULL;
    cfg.self_test = 0;
    cfg.sender_cpu = 4;
    cfg.receiver_cpu = 2;
    cfg.read_hz = 4000;
    cfg.chain_len = 64;

    if (dl_parse_args(argc, argv, &cfg) != 0) {
        dl_usage(argv[0]);
        return 2;
    }

    if (cfg.self_test) {
        return dl_self_test(&cfg);
    }
    return dl_run_real(&cfg);
}
