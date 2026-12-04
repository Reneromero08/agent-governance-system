#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "qemu-phase-tape-m9.h"

static int read_val(FILE *f, uint32_t *v, uint32_t L) {
    for (uint32_t i = 0; i < L; i++) {
        unsigned x;
        if (fscanf(f, "%x", &x) != 1) return -1;
        v[i] = (uint32_t)x;
    }
    return 0;
}

static void wmul(uint32_t *out, const uint32_t *a, const uint32_t *c,
                 const uint32_t *N, uint32_t L, uint32_t n, uint64_t *adds) {
    uint32_t acc[M9_MAX_LIMBS], base[M9_MAX_LIMBS], tab[32][M9_MAX_LIMBS];
    memset(acc, 0, sizeof(acc));
    memcpy(base, c, (size_t)L * 4);
    uint32_t windows = (n + 4) / 5;
    for (uint32_t j = 0; j < windows; j++) {
        memset(tab[0], 0, sizeof(tab[0]));
        for (uint32_t w = 1; w < 32; w++) {
            memcpy(tab[w], tab[w-1], (size_t)L * 4);
            m9_add_mod(tab[w], base, N, L);
            (*adds)++;
        }
        uint32_t bit = 5 * j, li = bit >> 5, off = bit & 31;
        uint32_t w = a[li] >> off;
        if (off > 27) w |= (li + 1 < L) ? (a[li+1] << (32 - off)) : 0;
        w &= 31;
        if (w) {
            m9_add_raw(acc, tab[w], L);
            (*adds)++;
        }
        for (int k = 0; k < 5; k++) {
            m9_add_mod(base, base, N, L);
            (*adds)++;
        }
    }
    while (m9_cmp(acc, N, L) >= 0) {
        m9_sub_raw(acc, N, L);
        (*adds)++;
    }
    memcpy(out, acc, (size_t)L * 4);
}

int main(void) {
    FILE *f = fopen("/tmp/opencode/e231_vec.txt", "r");
    if (!f) { perror("vec"); return 2; }
    uint32_t n, L;
    if (fscanf(f, "%u %u", &n, &L) != 2) return 2;
    uint32_t N[M9_MAX_LIMBS], c[M9_MAX_LIMBS], x[M9_MAX_LIMBS];
    uint32_t exp[M9_MAX_LIMBS], ci[M9_MAX_LIMBS];
    if (read_val(f, N, L) || read_val(f, c, L) || read_val(f, x, L) ||
        read_val(f, exp, L) || read_val(f, ci, L)) return 2;
    fclose(f);
    uint64_t adds = 0;
    uint32_t out[M9_MAX_LIMBS], t2[M9_MAX_LIMBS], y[M9_MAX_LIMBS];
    clock_t t0 = clock();
    wmul(out, x, c, N, L, n, &adds);
    double dt = (double)(clock() - t0) / CLOCKS_PER_SEC;
    int ok = m9_cmp(out, exp, L) == 0;

    /* in-place step: y += c*x; swap; y -= c_inv*x_new */
    memset(y, 0, sizeof(y));
    wmul(t2, x, c, N, L, n, &adds);
    m9_add_mod(y, t2, N, L);
    memcpy(out, x, sizeof(out));
    memcpy(x, y, sizeof(x));
    memcpy(y, out, sizeof(y));
    wmul(t2, x, ci, N, L, n, &adds);
    m9_sub_mod(y, t2, N, L);
    int y_zero = 1;
    for (uint32_t i = 0; i < L; i++) if (y[i]) y_zero = 0;
    int x_ok = m9_cmp(x, exp, L) == 0;
    printf("multiply=%s inplace_x=%s y_zero=%s adds=%llu time=%.2fs\n",
           ok ? "PASS" : "FAIL", x_ok ? "PASS" : "FAIL", y_zero ? "PASS" : "FAIL",
           (unsigned long long)adds, dt);
    return (ok && y_zero && x_ok) ? 0 : 1;
}
