#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "qemu-phase-tape-m9.h"

static int read_limbs(FILE *f, uint32_t *out, uint32_t L) {
    for (uint32_t i = 0; i < L; i++) {
        unsigned v;
        if (fscanf(f, "%x", &v) != 1) return -1;
        out[i] = (uint32_t)v;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "experiments/hw/mode9_vectors.txt";
    FILE *f = fopen(path, "r");
    if (!f) { perror("vectors"); return 2; }
    int fails = 0, cases = 0;
    uint32_t n, a, L;
    while (fscanf(f, "%u %u %u", &n, &a, &L) == 3) {
        uint32_t N[M9_MAX_LIMBS], x[M9_MAX_LIMBS], y[M9_MAX_LIMBS];
        uint32_t y0[M9_MAX_LIMBS], y1[M9_MAX_LIMBS], t[M9_MAX_LIMBS];
        if (read_limbs(f, N, L) || read_limbs(f, x, L) ||
            read_limbs(f, y, L) || read_limbs(f, y1, L)) {
            fprintf(stderr, "bad vector at case %d\n", cases);
            return 2;
        }
        memcpy(y0, y, sizeof(uint32_t) * L);
        m9_mul_small_mod(t, x, a, N, L);
        m9_add_mod(y, t, N, L);
        int mul_ok = (m9_cmp(y, y1, L) == 0);
        m9_sub_mod(y, t, N, L);
        int inv_ok = (m9_cmp(y, y0, L) == 0);
        printf("n=%4u a=%u L=%u mul=%s inv=%s\n", n, a, L,
               mul_ok ? "PASS" : "FAIL", inv_ok ? "PASS" : "FAIL");
        fails += !mul_ok + !inv_ok;
        cases++;
    }
    fclose(f);
    printf("%d cases, %d failures\n", cases, fails);
    return fails ? 1 : 0;
}
