/* E181: the catalytic tape and the 50.14 map inside a QEMU guest.
 *
 * CARRIER: catalytic_tape (guest RAM)
 * REPRO: python3 experiments/E181_qemu_tape.py
 * HARDWARE_DEPENDENCY: none (QEMU virtual substrate; no external device)
 *
 * The tape is a uint64_t array in guest RAM. The public samples (k,b) and the
 * fixed-point state x are written to it, the 50.14 map is iterated, the fixed point is
 * read, and the tape is uncomputed and checked with SHA-256. The guest prints one JSON
 * line per case to the serial console.
 */
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define MAXN 1024
#define MAXM 1024
#define PHASE 0xffffffffffffffffULL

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
    uint32_t a=c->h[0], b=c->h[1], d=c->h[3], e=c->h[4], f=c->h[5], g=c->h[6], h=c->h[7];
    uint32_t cc=c->h[2];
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
    const uint8_t *p = (const uint8_t *)data;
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

static void sha256_hex(const uint8_t *d, char *out) {
    static const char *hx = "0123456789abcdef";
    for (int i = 0; i < 32; i++) { out[2*i] = hx[d[i] >> 4]; out[2*i+1] = hx[d[i] & 15]; }
    out[64] = 0;
}

static void tape_digest(const uint64_t *tape, int cells, uint8_t out[32]) {
    sha256_ctx c; sha256_init(&c);
    for (int i = 0; i < cells; i++) {
        uint8_t le[8]; uint64_t v = tape[i];
        for (int j = 0; j < 8; j++) le[j] = (uint8_t)(v >> (8 * j));
        sha256_update(&c, le, 8);
    }
    sha256_final(&c, out);
}

/* ---------------- PRNG, samples, verifier, map ---------------- */
static uint64_t rng_state = 0x9E3779B97F4A7C15ULL;

static uint64_t xs(void) {
    uint64_t x = rng_state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng_state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double urand(void) { return (double)(xs() >> 11) * (1.0 / 9007199254740992.0); }

static void make_samples(int n, int d, int m, uint64_t *k, int *b) {
    for (int i = 0; i < m; i++) {
        k[i] = xs() % (uint64_t)n;
        double p = 0.5 * (1.0 + cos(2.0 * M_PI * (double)k[i] * (double)d / (double)n));
        b[i] = (urand() < p) ? 1 : -1;
    }
}

static int verify(int x, const uint64_t *k, const int *b, int m, int n) {
    double s = 0.0;
    for (int i = 0; i < m; i++)
        s += (double)b[i] * cos(2.0 * M_PI * (double)k[i] * (double)x / (double)n);
    return s > (double)m / 4.0;
}

static void run_case(const char *label, int n, int m, int d, int target) {
    rng_state = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n ^ ((uint64_t)d << 17);
    uint64_t k[MAXM]; int b[MAXM];
    make_samples(n, d, m, k, b);
    int cells = m + 1;
    uint64_t tape[MAXM + 1];
    for (int i = 0; i < cells; i++) tape[i] = xs();

    uint8_t before[32], restored[32];
    tape_digest(tape, cells, before);

    uint64_t code[MAXM], sd[MAXM];
    for (int i = 0; i < m; i++) {
        code[i] = 2 * k[i] + (b[i] > 0 ? 1 : 0);
        sd[i] = code[i] - tape[i];
        tape[i] = code[i];
    }
    uint64_t xd0 = 1 - tape[m];
    tape[m] = 1;

    uint64_t x = 1; int steps = 0; uint64_t xd[MAXN];
    while (x < (uint64_t)n / 2 && !verify((int)x, k, b, m, n)) {
        uint64_t nx = (x + 1) % (uint64_t)n;
        xd[steps] = nx - x;
        tape[m] += xd[steps];
        x = nx;
        steps++;
    }
    int fixed = (int)tape[m];
    int accept = verify(fixed, k, b, m, n);

    for (int i = steps - 1; i >= 0; i--) tape[m] -= xd[i];
    tape[m] -= xd0;
    for (int i = m - 1; i >= 0; i--) tape[i] -= sd[i];
    tape_digest(tape, cells, restored);
    int restore = memcmp(before, restored, 32) == 0;

    char hx[65]; sha256_hex(restored, hx);
    int target_hit = (fixed == target || fixed == n - target);
    printf("{\"label\":\"%s\",\"n\":%d,\"m\":%d,\"d\":%d,\"target\":%d,"
           "\"fixed\":%d,\"steps\":%d,\"cells\":%d,\"accept\":%s,"
           "\"restore\":%s,\"target_hit\":%s,\"digest\":\"%s\"}\n",
           label, n, m, d, target, fixed, steps, cells,
           accept ? "true" : "false", restore ? "true" : "false",
           target_hit ? "true" : "false", hx);
    fflush(stdout);
}

int main(void) {
    sha256_ctx c; sha256_init(&c); sha256_update(&c, "abc", 3);
    uint8_t h[32]; sha256_final(&c, h);
    char hx[65]; sha256_hex(h, hx);
    printf("{\"sha_selftest\":\"%s\"}\n", hx);
    run_case("true256", 256, 384, 97, 97);
    run_case("true512", 512, 432, 211, 211);
    run_case("true1024", 1024, 480, 377, 377);
    run_case("null512", 512, 432, 333, 211);
    return 0;
}
