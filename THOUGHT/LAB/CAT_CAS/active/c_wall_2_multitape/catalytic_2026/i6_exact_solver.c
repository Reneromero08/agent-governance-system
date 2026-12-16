/*
 * Exact GF(2) solver for the peeled C-Wall 3 m=4 five-shift readout system.
 *
 * Reduced system (f_0 eliminated using x = 0):
 *   For all x in F_2^4 \ {0} and r in F_2^s:
 *     sum_{j=1}^4 ( f_j(r) + f_j(r ^ A_j x) ) = [x == 15].
 *
 * Modes:
 *   full s A00 ... A33 [proof] [sol]
 *   ball R s A00 ... A33 [proof]
 *
 * The ball mode keeps only equations with Hamming weight(r) <= R.  A dual
 * proof supported there is also a full-system dual proof (sound motif check).
 * Output is deterministic ASCII.
 */
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_S 11
#define N_SHIFTS 4

static int parse_int_arg(const char *text, int lo, int hi) {
    char *end = NULL;
    long v;
    if (text == NULL || text[0] == '\0' || text[0] == '-') {
        return -1;
    }
    errno = 0;
    v = strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || v < lo || v > hi) {
        return -1;
    }
    return (int)v;
}

static int popcount32(uint32_t x) {
    return __builtin_popcount(x);
}

static uint32_t mat_mul(const uint32_t A[N_SHIFTS][4], int j, uint32_t x) {
    uint32_t out = 0;
    int c;
    for (c = 0; c < 4; c++) {
        if ((x >> c) & 1u) {
            out ^= A[j][c];
        }
    }
    return out;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n, sz);
    if (p == NULL) {
        fprintf(stderr, "allocation failed\n");
        exit(2);
    }
    return p;
}

static void print_table_hex(const uint64_t *solbits, int slot, int N) {
    int byte_count = N / 8;
    int b;
    for (b = 0; b < byte_count; b++) {
        unsigned val = 0;
        int bit;
        for (bit = 0; bit < 8; bit++) {
            int z = b * 8 + bit;
            size_t idx = (size_t)slot * (size_t)N + (size_t)z;
            if ((solbits[idx >> 6] >> (idx & 63)) & 1ULL) {
                val |= 1u << bit;
            }
        }
        printf("%02x", val);
    }
}

int main(int argc, char **argv) {
    int is_ball = 0;
    int R = -1;
    int s = 0;
    int argi = 2;
    int i, x, r, j;
    int want_proof = 0;
    int want_sol = 0;
    uint32_t A[N_SHIFTS][4];
    uint32_t shift[N_SHIFTS][16];
    int N, nvars, nwords, nrows;
    uint64_t *row = NULL;
    uint64_t *origin = NULL;
    uint64_t *piv = NULL;
    uint64_t *porig = NULL;
    uint64_t *proof_bits = NULL;
    unsigned char *used = NULL;
    unsigned char *piv_rhs = NULL;
    int *piv_lo = NULL;
    int *piv_ohi = NULL;
    int *xs = NULL;
    int *rs = NULL;
    int worig = 0;
    int inconsistent = 0;
    int rank = 0;

    if (argc < 3) {
        fprintf(stderr, "usage: %s full s A00..A33 [proof] [sol] | ball R s A00..A33 [proof]\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "full") == 0) {
        if (argc < 3 + 16) {
            fprintf(stderr, "missing matrix\n");
            return 2;
        }
        s = parse_int_arg(argv[2], 4, MAX_S);
        argi = 3;
    } else if (strcmp(argv[1], "ball") == 0) {
        if (argc < 4 + 16) {
            fprintf(stderr, "missing matrix\n");
            return 2;
        }
        is_ball = 1;
        R = parse_int_arg(argv[2], 0, MAX_S);
        s = parse_int_arg(argv[3], 4, MAX_S);
        argi = 4;
    } else {
        fprintf(stderr, "unknown mode\n");
        return 2;
    }
    if (s < 4 || s > MAX_S) {
        fprintf(stderr, "bad s\n");
        return 2;
    }
    if (is_ball && (R < 0 || R > s)) {
        fprintf(stderr, "bad R\n");
        return 2;
    }
    for (i = 0; i < 16; i++) {
        char *end = NULL;
        unsigned long v;
        if (argv[argi + i][0] == '-') {
            fprintf(stderr, "bad matrix entry\n");
            return 2;
        }
        errno = 0;
        v = strtoul(argv[argi + i], &end, 10);
        if (errno != 0 || end == argv[argi + i] || *end != '\0' || v >= (1UL << s)) {
            fprintf(stderr, "bad matrix entry\n");
            return 2;
        }
        A[i / 4][i % 4] = (uint32_t)v;
    }
    for (i = argi + 16; i < argc; i++) {
        if (strcmp(argv[i], "proof") == 0) {
            want_proof = 1;
        } else if (strcmp(argv[i], "sol") == 0) {
            want_sol = 1;
        } else {
            fprintf(stderr, "unknown option\n");
            return 2;
        }
    }

    N = 1 << s;
    nvars = N_SHIFTS * N;
    nwords = (nvars + 63) / 64;
    nrows = 0;
    if (is_ball) {
        for (x = 1; x < 16; x++) {
            for (r = 0; r < N; r++) {
                if (popcount32((uint32_t)r) <= R) {
                    nrows++;
                }
            }
        }
    } else {
        nrows = 15 * N;
    }
    for (j = 0; j < N_SHIFTS; j++) {
        for (x = 0; x < 16; x++) {
            shift[j][x] = mat_mul(A, j, (uint32_t)x);
        }
    }

    row = (uint64_t *)xcalloc((size_t)nwords, sizeof(uint64_t));
    piv = (uint64_t *)xcalloc((size_t)nvars * (size_t)nwords, sizeof(uint64_t));
    used = (unsigned char *)xcalloc((size_t)nvars, 1);
    piv_rhs = (unsigned char *)xcalloc((size_t)nvars, 1);
    piv_lo = (int *)xcalloc((size_t)nvars, sizeof(int));
    if (want_proof) {
        worig = (nrows + 63) / 64;
        origin = (uint64_t *)xcalloc((size_t)worig, sizeof(uint64_t));
        porig = (uint64_t *)xcalloc((size_t)nvars * (size_t)worig, sizeof(uint64_t));
        piv_ohi = (int *)xcalloc((size_t)nvars, sizeof(int));
        proof_bits = (uint64_t *)xcalloc((size_t)worig, sizeof(uint64_t));
    }
    if (is_ball) {
        xs = (int *)xcalloc((size_t)nrows, sizeof(int));
        rs = (int *)xcalloc((size_t)nrows, sizeof(int));
    }

    {
        int eq_idx = 0;
        int stop = 0;
        for (x = 1; x < 16 && !stop; x++) {
            int rhs_x = (x == 15) ? 1 : 0;
            for (r = 0; r < N && !stop; r++) {
                int rhs = rhs_x;
                int cur_ohi = 0;
                int reduced_zero = 0;
                if (is_ball && popcount32((uint32_t)r) > R) {
                    continue;
                }
                if (is_ball) {
                    xs[eq_idx] = x;
                    rs[eq_idx] = r;
                }
                memset(row, 0, (size_t)nwords * sizeof(uint64_t));
                for (j = 0; j < N_SHIFTS; j++) {
                    size_t i1 = (size_t)j * (size_t)N + (size_t)r;
                    size_t i2 = (size_t)j * (size_t)N + (size_t)(r ^ (int)shift[j][x]);
                    row[i1 >> 6] ^= 1ULL << (i1 & 63);
                    row[i2 >> 6] ^= 1ULL << (i2 & 63);
                }
                if (want_proof) {
                    memset(origin, 0, (size_t)worig * sizeof(uint64_t));
                    origin[eq_idx >> 6] = 1ULL << (eq_idx & 63);
                    cur_ohi = eq_idx >> 6;
                }
                for (;;) {
                    int w = nwords - 1;
                    int b;
                    while (w >= 0 && row[w] == 0) {
                        w--;
                    }
                    if (w < 0) {
                        reduced_zero = 1;
                        break;
                    }
                    b = (w << 6) + (63 - __builtin_clzll(row[w]));
                    if (!used[b]) {
                        uint64_t *dst = piv + (size_t)b * (size_t)nwords;
                        int lo = 0;
                        while (lo < nwords && row[lo] == 0) {
                            lo++;
                        }
                        memcpy(dst, row, (size_t)nwords * sizeof(uint64_t));
                        used[b] = 1;
                        piv_rhs[b] = (unsigned char)rhs;
                        piv_lo[b] = lo;
                        rank++;
                        if (want_proof) {
                            uint64_t *od = porig + (size_t)b * (size_t)worig;
                            memcpy(od, origin, (size_t)worig * sizeof(uint64_t));
                            piv_ohi[b] = cur_ohi;
                        }
                        break;
                    } else {
                        const uint64_t *pr = piv + (size_t)b * (size_t)nwords;
                        int lo = piv_lo[b];
                        int k;
                        for (k = lo; k <= w; k++) {
                            row[k] ^= pr[k];
                        }
                        rhs ^= (int)piv_rhs[b];
                        if (want_proof) {
                            const uint64_t *po = porig + (size_t)b * (size_t)worig;
                            int hi = cur_ohi > piv_ohi[b] ? cur_ohi : piv_ohi[b];
                            for (k = 0; k <= hi; k++) {
                                origin[k] ^= po[k];
                            }
                            cur_ohi = hi;
                        }
                    }
                }
                if (reduced_zero && rhs) {
                    inconsistent = 1;
                    if (want_proof) {
                        memcpy(proof_bits, origin, (size_t)worig * sizeof(uint64_t));
                    }
                    stop = 1;
                }
                eq_idx++;
            }
        }
    }

    if (inconsistent) {
        printf("UNSAT rank=%d\n", rank);
        if (want_proof) {
            int count = 0;
            int e;
            for (e = 0; e < nrows; e++) {
                if ((proof_bits[e >> 6] >> (e & 63)) & 1ULL) {
                    count++;
                }
            }
            printf("PROOF %d\n", count);
            for (e = 0; e < nrows; e++) {
                if ((proof_bits[e >> 6] >> (e & 63)) & 1ULL) {
                    int px, pr;
                    if (is_ball) {
                        px = xs[e];
                        pr = rs[e];
                    } else {
                        px = e / N + 1;
                        pr = e % N;
                    }
                    printf("P %d %d\n", px, pr);
                }
            }
        }
        free(row);
        free(piv);
        free(used);
        free(piv_rhs);
        free(piv_lo);
        if (want_proof) {
            free(origin);
            free(porig);
            free(piv_ohi);
            free(proof_bits);
        }
        if (is_ball) {
            free(xs);
            free(rs);
        }
        return 1;
    }

    {
        uint64_t *solbits = (uint64_t *)xcalloc((size_t)nwords, sizeof(uint64_t));
        int b;
        uint8_t *f[N_SHIFTS];
        long errors = 0;
        for (j = 0; j < N_SHIFTS; j++) {
            f[j] = (uint8_t *)xcalloc((size_t)N, 1);
        }
        for (b = 0; b < nvars; b++) {
            if (!used[b]) {
                continue;
            }
            {
                const uint64_t *pr = piv + (size_t)b * (size_t)nwords;
                int val = (int)piv_rhs[b];
                int wcur = b >> 6;
                int w;
                for (w = 0; w < wcur; w++) {
                    val ^= __builtin_popcountll(pr[w] & solbits[w]) & 1;
                }
                {
                    int rem = b & 63;
                    uint64_t mask = (rem == 0) ? 0ULL : ((1ULL << rem) - 1ULL);
                    val ^= __builtin_popcountll(pr[wcur] & solbits[wcur] & mask) & 1;
                }
                if (val) {
                    solbits[b >> 6] |= 1ULL << (b & 63);
                }
            }
        }
        for (j = 0; j < N_SHIFTS; j++) {
            int z;
            for (z = 0; z < N; z++) {
                size_t idx = (size_t)j * (size_t)N + (size_t)z;
                f[j][z] = (uint8_t)((solbits[idx >> 6] >> (idx & 63)) & 1ULL);
            }
        }
        for (x = 1; x < 16; x++) {
            int want = (x == 15) ? 1 : 0;
            for (r = 0; r < N; r++) {
                int acc = 0;
                if (is_ball && popcount32((uint32_t)r) > R) {
                    continue;
                }
                for (j = 0; j < N_SHIFTS; j++) {
                    acc ^= f[j][r ^ (int)shift[j][x]];
                    acc ^= f[j][r];
                }
                if (acc != want) {
                    errors++;
                }
            }
        }
        if (errors != 0) {
            fprintf(stderr, "internal solution verification failed: %ld\n", errors);
            return 3;
        }
        printf("SAT rank=%d verified=1 vars=%d\n", rank, nvars);
        if (want_sol && !is_ball) {
            printf("TABLES ");
            for (j = 0; j < N_SHIFTS; j++) {
                if (j) {
                    printf(" ");
                }
                print_table_hex(solbits, j, N);
            }
            printf("\n");
        }
        for (j = 0; j < N_SHIFTS; j++) {
            free(f[j]);
        }
        free(solbits);
    }
    free(row);
    free(piv);
    free(used);
    free(piv_rhs);
    free(piv_lo);
    if (want_proof) {
        free(origin);
        free(porig);
        free(piv_ohi);
        free(proof_bits);
    }
    if (is_ball) {
        free(xs);
        free(rs);
    }
    return 0;
}
