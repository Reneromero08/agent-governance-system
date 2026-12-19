/* z6_s4_mv_search.c - Matched-budget asymmetric Z_6 MV clique search.
 * Compares HPR S={1,3,4} (forbid 0,2,5) vs S={1,2,3,5} (forbid 0,4) at identical budget.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_M 2048
#define WORDS (MAX_M / 64)
#define MAX_H 12

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static uint8_t U[MAX_M][MAX_H];
static uint8_t V[MAX_M][MAX_H];
static uint64_t adj[MAX_M][WORDS];

static inline int dot6(const uint8_t *a, const uint8_t *b, int h) {
    int s = 0;
    for (int k = 0; k < h; k++) s += a[k] * b[k];
    return s % 6;
}

static int run_search(int h, int mode, int M, int restarts, uint64_t seed, int best_idx[MAX_M]) {
    /* mode 0 = HPR S={1,3,4} (forbid mask: bits 0,2,5 -> 0x25)
     * mode 1 = NEW S={1,2,3,5} (forbid mask: bits 0,4 -> 0x11)
     */
    const unsigned bad_mask = (mode == 0) ? ((1u << 0) | (1u << 2) | (1u << 5))
                                          : ((1u << 0) | (1u << 4));
    rng_state = seed;

    /* Sample M distinct pairs (u, v) with <u, v> = 0 mod 6 (mix symmetric & asymmetric) */
    int count = 0;
    while (count < M) {
        int sym = (count < M / 3);
        uint8_t u[MAX_H], v[MAX_H];
        int s = 0;
        for (int k = 0; k < h; k++) {
            u[k] = (uint8_t)(xorshift64() % 6);
            v[k] = sym ? u[k] : (uint8_t)(xorshift64() % 6);
            s += u[k] * v[k];
        }
        if (s % 6 != 0) continue;
        memcpy(U[count], u, (size_t)h);
        memcpy(V[count], v, (size_t)h);
        count++;
    }

    /* Build symmetric compatibility bitset graph */
    memset(adj, 0, sizeof(adj));
    for (int i = 0; i < M; i++) {
        for (int j = i + 1; j < M; j++) {
            int d1 = dot6(U[i], V[j], h);
            if ((bad_mask >> d1) & 1u) continue;
            int d2 = dot6(U[j], V[i], h);
            if ((bad_mask >> d2) & 1u) continue;
            adj[i][j >> 6] |= (1ULL << (j & 63));
            adj[j][i >> 6] |= (1ULL << (i & 63));
        }
    }

    int best_sz = 0;
    int cur[MAX_M];
    uint64_t cand[WORDS];

    for (int r = 0; r < restarts; r++) {
        int start = (int)(xorshift64() % (uint64_t)M);
        int sz = 0;
        cur[sz++] = start;
        memcpy(cand, adj[start], sizeof(cand));

        while (1) {
            /* Pick a candidate with highest degree inside cand (with small random tie-break) */
            int best_v = -1;
            int best_deg = -1;
            int seen = 0;
            for (int w = 0; w < WORDS; w++) {
                uint64_t bits = cand[w];
                while (bits) {
                    int b = __builtin_ctzll(bits);
                    bits &= bits - 1;
                    int v = (w << 6) | b;
                    if (v >= M) break;
                    int deg = 0;
                    for (int ww = 0; ww < WORDS; ww++) {
                        deg += __builtin_popcountll(cand[ww] & adj[v][ww]);
                    }
                    if (deg > best_deg || (deg == best_deg && (xorshift64() & 3ULL) == 0)) {
                        best_deg = deg;
                        best_v = v;
                    }
                    seen++;
                }
            }
            if (best_v < 0) break;
            cur[sz++] = best_v;
            for (int w = 0; w < WORDS; w++) cand[w] &= adj[best_v][w];
            if (seen == 1) break;
        }

        if (sz > best_sz) {
            best_sz = sz;
            memcpy(best_idx, cur, (size_t)sz * sizeof(int));
        }
    }
    return best_sz;
}

int main(int argc, char **argv) {
    int h = (argc > 1) ? atoi(argv[1]) : 8;
    int mode = (argc > 2) ? atoi(argv[2]) : 1;
    int M = (argc > 3) ? atoi(argv[3]) : 2048;
    int restarts = (argc > 4) ? atoi(argv[4]) : 400;
    uint64_t seed = (argc > 5) ? strtoull(argv[5], NULL, 10) : 20261216ULL;
    if (h < 2 || h > MAX_H || M > MAX_M) return 2;

    int best_idx[MAX_M];
    int sz = run_search(h, mode, M, restarts, seed, best_idx);
    printf("{\"h\": %d, \"mode\": %d, \"M\": %d, \"restarts\": %d, \"N\": %d, \"U\": [",
           h, mode, M, restarts, sz);
    for (int i = 0; i < sz; i++) {
        printf("%s[", i ? "," : "");
        for (int k = 0; k < h; k++) printf("%s%d", k ? "," : "", U[best_idx[i]][k]);
        printf("]");
    }
    printf("], \"V\": [");
    for (int i = 0; i < sz; i++) {
        printf("%s[", i ? "," : "");
        for (int k = 0; k < h; k++) printf("%s%d", k ? "," : "", V[best_idx[i]][k]);
        printf("]");
    }
    printf("]}\n");
    return 0;
}
