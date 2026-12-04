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
        if (w) { m9_add_raw(acc, tab[w], L); (*adds)++; }
        for (int k = 0; k < 5; k++) { m9_add_mod(base, base, N, L); (*adds)++; }
    }
    while (m9_cmp(acc, N, L) >= 0) { m9_sub_raw(acc, N, L); (*adds)++; }
    memcpy(out, acc, (size_t)L * 4);
}

int main(void) {
    FILE *f = fopen("/tmp/opencode/e231_traj_vec.txt", "r");
    if (!f) { perror("vec"); return 2; }
    uint32_t n, L, L1, L2;
    if (fscanf(f, "%u %u %u %u", &n, &L, &L1, &L2) != 4) return 2;
    uint32_t N[M9_MAX_LIMBS], g2[M9_MAX_LIMBS], g2i[M9_MAX_LIMBS];
    uint32_t xi[M9_MAX_LIMBS], xv[M9_MAX_LIMBS], exp[M9_MAX_LIMBS];
    if (read_val(f,N,L)||read_val(f,g2,L)||read_val(f,g2i,L)||
        read_val(f,xi,L)||read_val(f,xv,L)||read_val(f,exp,L)) return 2;
    fclose(f);
    uint64_t adds = 0;
    uint32_t x[M9_MAX_LIMBS], t[M9_MAX_LIMBS];
    memset(x, 0, sizeof(x)); x[0] = 1;
    clock_t t0 = clock();
    for (uint32_t s = 0; s < L1; s++) {
        wmul(t, x, g2, N, L, n, &adds); memcpy(x, t, sizeof(x));
        wmul(g2, g2, g2, N, L, n, &adds);
        wmul(g2i, g2i, g2i, N, L, n, &adds);
    }
    for (uint32_t s = 0; s < L2; s++) {
        wmul(t, x, xi, N, L, n, &adds); memcpy(x, t, sizeof(x));
        wmul(xi, xi, xi, N, L, n, &adds);
        wmul(xv, xv, xv, N, L, n, &adds);
    }
    double dt = (double)(clock() - t0) / CLOCKS_PER_SEC;
    int ok = m9_cmp(x, exp, L) == 0;
    printf("trajectory=%s steps=%u adds=%llu time=%.1fs\n",
           ok ? "PASS" : "FAIL", L1 + L2, (unsigned long long)adds, dt);
    return ok ? 0 : 1;
}
