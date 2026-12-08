#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#include "fast_gf_linalg.h"

/*
 * Fast OpenMP C solver exposed via ctypes:
 * Solves A * x = b (mod p) where A is (nr x nc) int64 row-major, b is (nr,) int64.
 * Writes pivs_out[0..rank-1] and sol_out[0..nc-1].
 * Returns rank (>= 0) if consistent, or -1 if inconsistent!
 */
int gf_solve_modp_c(const int64_t *A_in, const int64_t *b_in, int nr, int nc,
                    uint64_t p, int *pivs_out, int64_t *sol_out) {
    omp_set_num_threads(8);
    int C_tot = nc + 1;
    uint64_t *M = (uint64_t *)malloc((size_t)nr * C_tot * sizeof(uint64_t));
    for (int r = 0; r < nr; r++) {
        uint64_t *dst = M + (size_t)r * C_tot;
        const int64_t *src = A_in + (size_t)r * nc;
        for (int c = 0; c < nc; c++) {
            int64_t v = src[c] % (int64_t)p;
            dst[c] = (uint64_t)(v < 0 ? v + (int64_t)p : v);
        }
        int64_t bv = b_in[r] % (int64_t)p;
        dst[nc] = (uint64_t)(bv < 0 ? bv + (int64_t)p : bv);
    }
    int *pivs = (int *)malloc((size_t)(nr < nc ? nr : nc) * sizeof(int));
    int rk = gf_rref_partial(M, nr, nc, C_tot, p, pivs);
    for (int r = rk; r < nr; r++) {
        if (M[(size_t)r * C_tot + nc] != 0) {
            free(pivs);
            free(M);
            return -1;
        }
    }
    memset(sol_out, 0, (size_t)nc * sizeof(int64_t));
    for (int i = 0; i < rk; i++) {
        pivs_out[i] = pivs[i];
        sol_out[pivs[i]] = (int64_t)M[(size_t)i * C_tot + nc];
    }
    free(pivs);
    free(M);
    return rk;
}
