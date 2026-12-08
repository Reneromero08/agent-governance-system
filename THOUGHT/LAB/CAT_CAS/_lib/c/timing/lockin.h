#ifndef CAT_CAS_TIMING_LOCKIN_H
#define CAT_CAS_TIMING_LOCKIN_H

#include <math.h>
#include <stdint.h>

#define CAT_CAS_PI 3.14159265358979323846

/*
 * Hann-windowed quadrature lock-in demodulator.
 *
 * t[i] is a TSC tick count, t0 is the reference tick, and tsc_hz is the TSC
 * frequency.  The reference phase is measured relative to t0.  I and Q are
 * normalized so a pure cosine at freq_hz with amplitude A produces
 * out_I approximately A, out_Q approximately 0, and out_mag approximately A.
 */
static inline void lockin_demod(const uint64_t *t, const double *x, int n,
                                double freq_hz, uint64_t t0, double tsc_hz,
                                double *out_I, double *out_Q, double *out_mag) {
    double acc_i = 0.0;
    double acc_q = 0.0;
    double sum_w = 0.0;
    double denom;
    double scale;
    int i;

    if (out_I == NULL || out_Q == NULL || out_mag == NULL) {
        return;
    }

    *out_I = 0.0;
    *out_Q = 0.0;
    *out_mag = 0.0;

    if (n <= 0 || t == NULL || x == NULL || tsc_hz <= 0.0) {
        return;
    }

    denom = (n > 1) ? (double)(n - 1) : 1.0;
    for (i = 0; i < n; i++) {
        double w;
        double dt;
        double phase;
        double sample;

        if (n == 1) {
            w = 1.0;
        } else {
            w = 0.5 - 0.5 * cos((2.0 * CAT_CAS_PI * (double)i) / denom);
        }

        dt = ((double)t[i] - (double)t0) / tsc_hz;
        phase = 2.0 * CAT_CAS_PI * freq_hz * dt;
        sample = x[i] * w;

        acc_i += sample * cos(phase);
        acc_q += sample * sin(phase);
        sum_w += w;
    }

    if (sum_w <= 0.0) {
        return;
    }

    scale = 2.0 / sum_w;
    *out_I = acc_i * scale;
    *out_Q = acc_q * scale;
    *out_mag = sqrt((*out_I * *out_I) + (*out_Q * *out_Q));
}

#endif /* CAT_CAS_TIMING_LOCKIN_H */
