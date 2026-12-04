/*
 * E190: the secret phase oracle for the information-boundary closure.
 * qemu_phase_tape: a QEMU PCI device carrying a dirty phase/pi tape.
 *
 * The device is the lab's virtual hardware stack: a tape of N phase/pi cells and N
 * public correlation scores. The guest (or qtest) writes the public score table and the
 * phase cells. On START the device scans the tape for the first accepting score, returns
 * the fixed point, its steps, and its phase, and computes SHA-256 over the tape. The scan
 * only reads the tape; the digest before and after START is identical. RESTORE clears the
 * tape and the digest.
 *
 * The device is deterministic. The scan is the 50.14 fixed-point search in virtual
 * hardware, not on the guest CPU.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
#include "qemu/osdep.h"
#include "hw/pci/pci.h"
#include "hw/pci/pci_device.h"
#include "hw/qdev-properties.h"
#include "qemu/module.h"
#include "qemu/units.h"
#include "qom/object.h"
#include <math.h>

#define TYPE_QEMU_PHASE_TAPE "qemu-phase-tape"
OBJECT_DECLARE_SIMPLE_TYPE(QemuPhaseTapeState, QEMU_PHASE_TAPE)

#define TAPE_VENDOR_ID PCI_VENDOR_ID_QEMU
#define TAPE_DEVICE_ID 0x11f2
#define TAPE_MAGIC 0x54505431u /* TPT1 */
#define TAPE_ABI 0x00010000u
#define TAPE_MAX_N 2048
#define TAPE_MAX_C 64
#define TAPE_BAR_SIZE 0x800000
#define TAPE_SCORE_OFF 0x1000
#define TAPE_PHASE_OFF 0x3000
#define TAPE_J_OFF 0x8000
#define TAPE_EDGE_OFF 0x8000

enum TapeRegister {
    REG_MAGIC = 0x000,
    REG_ABI = 0x004,
    REG_STATUS = 0x008,
    REG_ERROR = 0x00c,
    REG_N = 0x010,
    REG_THRESH = 0x014,
    REG_FIXED = 0x018,
    REG_STEPS = 0x01c,
    REG_COMMAND = 0x020,
    REG_PHASE = 0x024,
    REG_ITER = 0x028,
    REG_KAPPA = 0x02c,
    REG_TEMP = 0x030,
    REG_SEED = 0x034,
    REG_MODE = 0x038,
    REG_EDGES = 0x03c,
    REG_DIGEST0 = 0x040,
    REG_C = 0x060,
    REG_WINDING = 0x064,
    REG_SECRET = 0x068,
    REG_A = 0x06c,
};

enum TapeCommand {
    CMD_START = 1,
    CMD_RESTORE = 2,
};

enum TapeStatus {
    ST_IDLE = 0,
    ST_DONE = 1,
    ST_NOTFOUND = 2,
};

struct QemuPhaseTapeState {
    PCIDevice parent_obj;
    MemoryRegion mmio;
    uint32_t n;
    int32_t thresh;
    uint32_t status;
    uint32_t error;
    uint32_t fixed;
    uint32_t steps;
    uint32_t phase;
    uint32_t iter;
    uint32_t mode;
    uint32_t seed;
    uint32_t edges;
    uint32_t c;
    int32_t winding;
    int32_t secret;
    uint32_t a;
    int32_t kappa;
    int32_t temp;
    int32_t scores[TAPE_MAX_N];
    uint32_t phases[TAPE_MAX_N];
    int8_t J[TAPE_MAX_N * TAPE_MAX_N];
    uint8_t digest[32];
};

/* ---------------- SHA-256 ---------------- */
typedef struct { uint32_t h[8]; uint64_t len; uint8_t buf[64]; size_t n; } sha256_ctx;

static const uint32_t K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
    0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
    0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
    0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
    0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
    0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
};

static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

static void sha256_block(sha256_ctx *c, const uint8_t *p) {
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = ((uint32_t)p[4*i] << 24) | ((uint32_t)p[4*i+1] << 16) |
               ((uint32_t)p[4*i+2] << 8) | (uint32_t)p[4*i+3];
    for (int i = 16; i < 64; i++) {
        uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a=c->h[0], b=c->h[1], cc=c->h[2], d=c->h[3];
    uint32_t e=c->h[4], f=c->h[5], g=c->h[6], h=c->h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1; d = cc; cc = b; b = a; a = t1 + t2;
    }
    c->h[0] += a; c->h[1] += b; c->h[2] += cc; c->h[3] += d;
    c->h[4] += e; c->h[5] += f; c->h[6] += g; c->h[7] += h;
}

static void sha256_init(sha256_ctx *c) {
    c->h[0]=0x6a09e667; c->h[1]=0xbb67ae85; c->h[2]=0x3c6ef372; c->h[3]=0xa54ff53a;
    c->h[4]=0x510e527f; c->h[5]=0x9b05688c; c->h[6]=0x1f83d9ab; c->h[7]=0x5be0cd19;
    c->len=0; c->n=0;
}

static void sha256_update(sha256_ctx *c, const void *data, size_t len) {
    const uint8_t *p = data;
    c->len += len;
    if (c->n) {
        size_t take = 64 - c->n;
        if (take > len) take = len;
        memcpy(c->buf + c->n, p, take);
        c->n += take; p += take; len -= take;
        if (c->n == 64) { sha256_block(c, c->buf); c->n = 0; }
    }
    while (len >= 64) { sha256_block(c, p); p += 64; len -= 64; }
    if (len) { memcpy(c->buf, p, len); c->n = len; }
}

static void sha256_final(sha256_ctx *c, uint8_t out[32]) {
    uint64_t bits = c->len * 8;
    uint8_t pad[128];
    size_t rem = (c->n + 1) % 64;
    size_t zeros = (rem <= 56) ? (56 - rem) : (120 - rem);
    pad[0] = 0x80;
    memset(pad + 1, 0, zeros + 8);
    for (int i = 0; i < 8; i++) pad[1 + zeros + i] = (uint8_t)(bits >> (56 - 8 * i));
    sha256_update(c, pad, 1 + zeros + 8);
    for (int i = 0; i < 8; i++) {
        out[4*i]   = (uint8_t)(c->h[i] >> 24);
        out[4*i+1] = (uint8_t)(c->h[i] >> 16);
        out[4*i+2] = (uint8_t)(c->h[i] >> 8);
        out[4*i+3] = (uint8_t)(c->h[i]);
    }
}

static void tape_digest(QemuPhaseTapeState *s) {
    sha256_ctx c;
    sha256_init(&c);
    for (uint32_t i = 0; i < s->n; i++) {
        uint32_t v = (uint32_t)s->scores[i];
        uint8_t le[4] = { v, v >> 8, v >> 16, v >> 24 };
        sha256_update(&c, le, 4);
    }
    if (s->mode == 1 || s->mode == 2) {
        sha256_update(&c, s->J, (size_t)s->n * s->n);
    } else if (s->mode == 3) {
        /* the factor is derived from scores; the scores are the tape */
    } else if (s->mode == 4) {
        sha256_update(&c, s->J, (size_t)s->edges * 4);
    } else if (s->mode == 5) {
        sha256_update(&c, s->J, (size_t)s->n);
    } else if (s->mode == 7) {
        uint32_t v = (uint32_t)s->secret;
        uint8_t le[4] = { v, v >> 8, v >> 16, v >> 24 };
        sha256_update(&c, le, 4);
        for (uint32_t i = 0; i < s->n; i++) {
            uint32_t p = s->phases[i];
            uint8_t ple[4] = { p, p >> 8, p >> 16, p >> 24 };
            sha256_update(&c, ple, 4);
        }
    } else if (s->mode == 8) {
        uint32_t v = s->a;
        uint8_t le[4] = { v, v >> 8, v >> 16, v >> 24 };
        sha256_update(&c, le, 4);
        uint32_t mm = s->iter;
        if (mm > TAPE_MAX_N) mm = TAPE_MAX_N;
        for (uint32_t i = 0; i < mm; i++) {
            uint32_t p = s->phases[i];
            uint8_t ple[4] = { p, p >> 8, p >> 16, p >> 24 };
            sha256_update(&c, ple, 4);
        }
    } else {
        for (uint32_t i = 0; i < s->n; i++) {
            uint32_t v = s->phases[i];
            uint8_t le[4] = { v, v >> 8, v >> 16, v >> 24 };
            sha256_update(&c, le, 4);
        }
    }
    sha256_final(&c, s->digest);
}

static uint64_t tape_rand(uint64_t *st) {
    uint64_t x = *st;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static void tape_relax(QemuPhaseTapeState *s) {
    uint32_t n = s->n;
    if (n < 2 || n > TAPE_MAX_N) {
        s->error = 1;
        return;
    }
    double h[TAPE_MAX_N], th[TAPE_MAX_N];
    double maxabs = 1.0;
    for (uint32_t i = 0; i < n; i++)
        if (fabs((double)s->scores[i]) > maxabs) maxabs = fabs((double)s->scores[i]);
    for (uint32_t i = 0; i < n; i++) h[i] = (double)s->scores[i] / maxabs;
    uint64_t st = s->seed ? s->seed : 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0; i < n; i++)
        th[i] = 2.0 * M_PI * ((double)(tape_rand(&st) >> 11) / 9007199254740992.0);
    double dt = 0.1;
    double kappa = (double)s->kappa / 65536.0;
    double temp = (double)s->temp / 65536.0;
    uint32_t iters = s->iter ? s->iter : 80;
    for (uint32_t t = 0; t < iters; t++) {
        for (uint32_t i = 0; i < n; i++) {
            double coup = 0.0;
            for (uint32_t j = 0; j < n; j++)
                coup += (double)s->J[i * n + j] * sin(th[j] - th[i]);
            double noise = temp * (2.0 * ((double)(tape_rand(&st) >> 11) / 9007199254740992.0) - 1.0);
            double dth = -h[i] * sin(th[i]) - kappa * coup + noise;
            th[i] += dt * dth;
            while (th[i] > 2.0 * M_PI) th[i] -= 2.0 * M_PI;
            while (th[i] < 0.0) th[i] += 2.0 * M_PI;
        }
    }
    double best = -1e300;
    uint32_t win = 0;
    for (uint32_t i = 0; i < n; i++) {
        double v = h[i] * cos(th[i]);
        if (v > best) { best = v; win = i; }
    }
    s->fixed = win;
    s->steps = iters;
    s->phase = (uint32_t)(th[win] / (2.0 * M_PI) * 4294967296.0);
    s->status = ST_DONE;
}

static double tape_rand01(uint64_t *st) {
    return (double)(tape_rand(st) >> 11) / 9007199254740992.0;
}

static void tape_gibbs(QemuPhaseTapeState *s) {
    uint32_t n = s->n;
    if (n < 2 || n > TAPE_MAX_N) {
        s->error = 1;
        return;
    }
    int8_t x[TAPE_MAX_N];
    double bias[TAPE_MAX_N];
    double maxabs = 1.0;
    for (uint32_t i = 0; i < n; i++)
        if (fabs((double)s->scores[i]) > maxabs) maxabs = fabs((double)s->scores[i]);
    double bs = (double)s->temp / 65536.0;
    for (uint32_t i = 0; i < n; i++)
        bias[i] = bs * (double)s->scores[i] / maxabs;
    double beta = (double)s->kappa / 65536.0;
    uint64_t st = s->seed ? s->seed : 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0; i < n; i++)
        x[i] = (tape_rand(&st) & 1) ? 1 : -1;
    uint32_t sweeps = s->iter ? s->iter : 30;
    for (uint32_t t = 0; t < sweeps; t++) {
        for (uint32_t i = 0; i < n; i++) {
            double h = bias[i];
            for (uint32_t j = 0; j < n; j++)
                h += (double)s->J[i * n + j] * (double)x[j];
            double p = 1.0 / (1.0 + exp(-2.0 * beta * h));
            x[i] = (tape_rand01(&st) < p) ? 1 : -1;
        }
    }
    for (uint32_t i = 0; i < n; i++)
        s->phases[i] = (x[i] > 0) ? 0 : (1u << 31);
    s->fixed = 0;
    s->steps = sweeps;
    s->phase = 0;
    s->status = ST_DONE;
}

static uint32_t tape_edge_word(const QemuPhaseTapeState *s, uint32_t k) {
    const uint8_t *p = (const uint8_t *)s->J + (size_t)4 * k;
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void tape_factored(QemuPhaseTapeState *s) {
    uint32_t n = s->n;
    if (n < 2 || n > TAPE_MAX_N) {
        s->error = 1;
        return;
    }
    int8_t x[TAPE_MAX_N];
    int64_t S = 0;
    double beta = (double)s->kappa / 65536.0;
    uint64_t st = s->seed ? s->seed : 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0; i < n; i++) {
        x[i] = (tape_rand(&st) & 1) ? 1 : -1;
        S += (int64_t)(s->scores[i] >= 0 ? 1 : -1) * (int64_t)x[i];
    }
    uint32_t sweeps = s->iter ? s->iter : 30;
    for (uint32_t t = 0; t < sweeps; t++) {
        for (uint32_t i = 0; i < n; i++) {
            int ai = s->scores[i] >= 0 ? 1 : -1;
            int xi = x[i];
            double h = (double)ai * (double)(S - (int64_t)ai * xi);
            double p = 1.0 / (1.0 + exp(-2.0 * beta * h));
            int nx = (tape_rand01(&st) < p) ? 1 : -1;
            S += (int64_t)ai * (nx - xi);
            x[i] = nx;
        }
    }
    for (uint32_t i = 0; i < n; i++)
        s->phases[i] = (x[i] > 0) ? 0 : (1u << 31);
    s->fixed = 0;
    s->steps = sweeps;
    s->phase = 0;
    s->status = ST_DONE;
}

static void tape_sparse(QemuPhaseTapeState *s) {
    uint32_t n = s->n, c = s->c;
    if (n < 2 || n > TAPE_MAX_N || c < 1 || c > TAPE_MAX_C ||
        (uint64_t)c * n > s->edges ||
        (uint64_t)s->edges * 4 > (uint64_t)TAPE_MAX_N * TAPE_MAX_N) {
        s->error = 1;
        return;
    }
    int8_t x[TAPE_MAX_N];
    double beta = (double)s->kappa / 65536.0;
    uint64_t st = s->seed ? s->seed : 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0; i < n; i++)
        x[i] = (tape_rand(&st) & 1) ? 1 : -1;
    uint32_t sweeps = s->iter ? s->iter : 30;
    for (uint32_t t = 0; t < sweeps; t++) {
        for (uint32_t i = 0; i < n; i++) {
            int h = 0;
            for (uint32_t k = 0; k < c; k++) {
                uint32_t w = tape_edge_word(s, i * c + k);
                uint32_t j = w & 0x7ffu;
                int sign = (w >> 22) & 1u ? 1 : -1;
                if (j < n)
                    h += sign * (int)x[j];
            }
            double p = 1.0 / (1.0 + exp(-2.0 * beta * (double)h));
            x[i] = (tape_rand01(&st) < p) ? 1 : -1;
        }
    }
    for (uint32_t i = 0; i < n; i++)
        s->phases[i] = (x[i] > 0) ? 0 : (1u << 31);
    s->fixed = 0;
    s->steps = sweeps;
    s->phase = 0;
    s->status = ST_DONE;
}

static void tape_carried(QemuPhaseTapeState *s) {
    uint32_t n = s->n;
    if (n < 2 || n > TAPE_MAX_N) {
        s->error = 1;
        return;
    }
    int8_t x[TAPE_MAX_N];
    int64_t S = 0;
    double beta = (double)s->kappa / 65536.0;
    uint64_t st = s->seed ? s->seed : 0x9E3779B97F4A7C15ULL;
    for (uint32_t i = 0; i < n; i++) {
        x[i] = (tape_rand(&st) & 1) ? 1 : -1;
        S += (int64_t)(s->J[i] >= 0 ? 1 : -1) * (int64_t)x[i];
    }
    uint32_t sweeps = s->iter ? s->iter : 30;
    for (uint32_t t = 0; t < sweeps; t++) {
        for (uint32_t i = 0; i < n; i++) {
            int ai = s->J[i] >= 0 ? 1 : -1;
            int xi = x[i];
            double h = (double)ai * (double)(S - (int64_t)ai * xi);
            double p = 1.0 / (1.0 + exp(-2.0 * beta * h));
            int nx = (tape_rand01(&st) < p) ? 1 : -1;
            S += (int64_t)ai * (nx - xi);
            x[i] = nx;
        }
    }
    for (uint32_t i = 0; i < n; i++)
        s->phases[i] = (x[i] > 0) ? 0 : (1u << 31);
    s->fixed = 0;
    s->steps = sweeps;
    s->phase = 0;
    s->status = ST_DONE;
}

static void tape_winding(QemuPhaseTapeState *s) {
    uint32_t n = s->n;
    if (n < 2 || n > TAPE_MAX_N) {
        s->error = 1;
        return;
    }
    int64_t sum = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t a = s->phases[i];
        uint32_t b = s->phases[(i + 1) % n];
        sum += (int64_t)(int32_t)(b - a);
    }
    s->winding = (int32_t)llround((double)sum / 4294967296.0);
    s->fixed = 0;
    s->steps = n;
    s->phase = 0;
    s->status = ST_DONE;
}

static void tape_secret(QemuPhaseTapeState *s) {
    uint32_t n = s->n;
    int32_t d = s->secret;
    if (n < 2 || n > TAPE_MAX_N) {
        s->error = 1;
        return;
    }
    d %= (int32_t)n;
    if (d < 0)
        d += (int32_t)n;
    for (uint32_t k = 0; k < n; k++) {
        uint64_t v = ((uint64_t)d * k) % n;
        s->phases[k] = (uint32_t)(v * 4294967296ULL / n);
    }
    tape_winding(s);
}

static void tape_modpow(QemuPhaseTapeState *s) {
    uint32_t n = s->n;
    uint32_t m = s->iter;
    uint32_t a = s->a;
    if (n < 2 || n > TAPE_MAX_N || m < 2 || m > TAPE_MAX_N || a < 2) {
        s->error = 1;
        return;
    }
    uint64_t x = 1 % n;
    for (uint32_t k = 0; k < m; k++) {
        s->phases[k] = (uint32_t)((x * 4294967296ULL) / n);
        x = (x * a) % n;
    }
    s->fixed = 0;
    s->steps = m;
    s->phase = s->phases[m - 1];
    s->status = ST_DONE;
}

static void tape_start(QemuPhaseTapeState *s) {
    s->status = ST_NOTFOUND;
    s->error = 0;
    s->fixed = 0;
    s->steps = 0;
    s->phase = 0;
    if (s->n < 2 || s->n > TAPE_MAX_N) {
        s->error = 1;
        tape_digest(s);
        return;
    }
    if (s->mode == 1) {
        tape_relax(s);
        tape_digest(s);
        return;
    }
    if (s->mode == 2) {
        tape_gibbs(s);
        tape_digest(s);
        return;
    }
    if (s->mode == 3) {
        tape_factored(s);
        tape_digest(s);
        return;
    }
    if (s->mode == 4) {
        tape_sparse(s);
        tape_digest(s);
        return;
    }
    if (s->mode == 5) {
        tape_carried(s);
        tape_digest(s);
        return;
    }
    if (s->mode == 6) {
        tape_winding(s);
        tape_digest(s);
        return;
    }
    if (s->mode == 7) {
        tape_secret(s);
        tape_digest(s);
        return;
    }
    if (s->mode == 8) {
        tape_modpow(s);
        tape_digest(s);
        return;
    }
    for (uint32_t x = 1; x <= s->n / 2; x++) {
        if (s->scores[x] > s->thresh) {
            s->fixed = x;
            s->steps = x;
            s->phase = s->phases[x];
            s->status = ST_DONE;
            break;
        }
    }
    tape_digest(s);
}

static uint64_t tape_read(void *opaque, hwaddr addr, unsigned size) {
    QemuPhaseTapeState *s = opaque;
    if (addr >= TAPE_J_OFF && addr < TAPE_J_OFF + (hwaddr)TAPE_MAX_N * TAPE_MAX_N) {
        uint32_t idx = (uint32_t)(addr - TAPE_J_OFF);
        uint64_t v = (uint8_t)s->J[idx];
        if (size == 4)
            v |= (uint64_t)(uint8_t)s->J[idx + 1] << 8 |
                 (uint64_t)(uint8_t)s->J[idx + 2] << 16 |
                 (uint64_t)(uint8_t)s->J[idx + 3] << 24;
        return v;
    }
    if (addr >= TAPE_SCORE_OFF && addr < TAPE_SCORE_OFF + 4 * TAPE_MAX_N) {
        return (uint32_t)s->scores[(addr - TAPE_SCORE_OFF) / 4];
    }
    if (addr >= TAPE_PHASE_OFF && addr < TAPE_PHASE_OFF + 4 * TAPE_MAX_N) {
        return s->phases[(addr - TAPE_PHASE_OFF) / 4];
    }
    if (addr >= REG_DIGEST0 && addr < REG_DIGEST0 + 32) {
        uint32_t i = (addr - REG_DIGEST0) / 4;
        return ((uint32_t)s->digest[4*i] << 24) |
               ((uint32_t)s->digest[4*i+1] << 16) |
               ((uint32_t)s->digest[4*i+2] << 8) |
               (uint32_t)s->digest[4*i+3];
    }
    switch (addr) {
    case REG_MAGIC: return TAPE_MAGIC;
    case REG_ABI: return TAPE_ABI;
    case REG_STATUS: return s->status;
    case REG_ERROR: return s->error;
    case REG_N: return s->n;
    case REG_THRESH: return (uint32_t)s->thresh;
    case REG_FIXED: return s->fixed;
    case REG_STEPS: return s->steps;
    case REG_PHASE: return s->phase;
    case REG_ITER: return s->iter;
    case REG_KAPPA: return (uint32_t)s->kappa;
    case REG_TEMP: return (uint32_t)s->temp;
    case REG_SEED: return s->seed;
    case REG_MODE: return s->mode;
    case REG_EDGES: return s->edges;
    case REG_C: return s->c;
    case REG_WINDING: return (uint32_t)s->winding;
    case REG_SECRET: return (uint32_t)s->secret;
    case REG_A: return s->a;
    default: return 0;
    }
}

static void tape_write(void *opaque, hwaddr addr, uint64_t value, unsigned size) {
    QemuPhaseTapeState *s = opaque;
    if (addr >= TAPE_J_OFF && addr < TAPE_J_OFF + (hwaddr)TAPE_MAX_N * TAPE_MAX_N) {
        uint32_t idx = (uint32_t)(addr - TAPE_J_OFF);
        s->J[idx] = (int8_t)(value & 0xff);
        if (size == 4) {
            s->J[idx + 1] = (int8_t)((value >> 8) & 0xff);
            s->J[idx + 2] = (int8_t)((value >> 16) & 0xff);
            s->J[idx + 3] = (int8_t)((value >> 24) & 0xff);
        }
        return;
    }
    if (addr >= TAPE_SCORE_OFF && addr < TAPE_SCORE_OFF + 4 * TAPE_MAX_N) {
        s->scores[(addr - TAPE_SCORE_OFF) / 4] = (int32_t)value;
        return;
    }
    if (addr >= TAPE_PHASE_OFF && addr < TAPE_PHASE_OFF + 4 * TAPE_MAX_N) {
        s->phases[(addr - TAPE_PHASE_OFF) / 4] = (uint32_t)value;
        return;
    }
    switch (addr) {
    case REG_N:
        if (value <= TAPE_MAX_N) s->n = (uint32_t)value;
        break;
    case REG_THRESH:
        s->thresh = (int32_t)value;
        break;
    case REG_ITER:
        s->iter = (uint32_t)value;
        break;
    case REG_KAPPA:
        s->kappa = (int32_t)value;
        break;
    case REG_TEMP:
        s->temp = (int32_t)value;
        break;
    case REG_SEED:
        s->seed = (uint32_t)value;
        break;
    case REG_MODE:
        s->mode = (uint32_t)value;
        break;
    case REG_EDGES:
        s->edges = (uint32_t)value;
        break;
    case REG_C:
        s->c = (uint32_t)value;
        break;
    case REG_SECRET:
        s->secret = (int32_t)value;
        break;
    case REG_A:
        s->a = (uint32_t)value;
        break;
    case REG_COMMAND:
        if (value == CMD_START) {
            tape_start(s);
        } else if (value == CMD_RESTORE) {
            memset(s->scores, 0, sizeof(s->scores));
            memset(s->phases, 0, sizeof(s->phases));
            memset(s->J, 0, sizeof(s->J));
            memset(s->digest, 0, sizeof(s->digest));
            s->edges = 0;
            s->c = 0;
            s->winding = 0;
            s->secret = 0;
            s->a = 0;
            s->status = ST_IDLE;
            s->error = 0;
            s->fixed = 0;
            s->steps = 0;
            s->phase = 0;
        }
        break;
    default:
        break;
    }
}

static const MemoryRegionOps tape_ops = {
    .read = tape_read,
    .write = tape_write,
    .endianness = DEVICE_LITTLE_ENDIAN,
    .valid = { .min_access_size = 4, .max_access_size = 4 },
    .impl = { .min_access_size = 4, .max_access_size = 4 },
};

static void qemu_phase_tape_realize(PCIDevice *pdev, Error **errp) {
    QemuPhaseTapeState *s = QEMU_PHASE_TAPE(pdev);
    memory_region_init_io(&s->mmio, OBJECT(s), &tape_ops, s,
                          "qemu-phase-tape-mmio", TAPE_BAR_SIZE);
    pci_register_bar(pdev, 0, PCI_BASE_ADDRESS_SPACE_MEMORY, &s->mmio);
}

static void qemu_phase_tape_class_init(ObjectClass *klass, const void *data) {
    DeviceClass *dc = DEVICE_CLASS(klass);
    PCIDeviceClass *k = PCI_DEVICE_CLASS(klass);
    k->realize = qemu_phase_tape_realize;
    k->vendor_id = TAPE_VENDOR_ID;
    k->device_id = TAPE_DEVICE_ID;
    k->revision = 0;
    k->class_id = PCI_CLASS_OTHERS;
    set_bit(DEVICE_CATEGORY_MISC, dc->categories);
    dc->desc = "QEMU phase/pi tape";
}

static const TypeInfo qemu_phase_tape_info = {
    .name = TYPE_QEMU_PHASE_TAPE,
    .parent = TYPE_PCI_DEVICE,
    .instance_size = sizeof(QemuPhaseTapeState),
    .class_init = qemu_phase_tape_class_init,
    .interfaces = (InterfaceInfo[]) {
        { INTERFACE_CONVENTIONAL_PCI_DEVICE },
        { },
    },
};

static void qemu_phase_tape_register_types(void) {
    type_register_static(&qemu_phase_tape_info);
}

type_init(qemu_phase_tape_register_types)
