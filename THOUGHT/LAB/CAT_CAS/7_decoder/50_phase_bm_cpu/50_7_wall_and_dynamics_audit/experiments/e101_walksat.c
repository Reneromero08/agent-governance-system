/* E101: C WalkSAT for the factoring CNF.
 *
 * usage: e101_walksat <cnf> <restarts> <max_flips> <noise_percent> <seed>
 *
 * CNF format: nvars nclauses, then one line per clause: len lit1 ... litlen.
 * Output on success:
 *   success <nflips> <nvars>
 *   <initial assignment bits, nvars chars>
 *   <flip var indices, space separated>
 * On failure: fail <nvars>
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <limits.h>

static uint64_t rng_state;
static uint64_t xorshift64(void) {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}
static int randint(int n) { return (int)(xorshift64() % (uint64_t)n); }

static int clause_sat(const int *lits, int len, const unsigned char *assign) {
    for (int i = 0; i < len; i++) {
        int l = lits[i];
        int v = (l > 0 ? l : -l) - 1;
        if ((assign[v] == 1) == (l > 0)) return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "args: cnf restarts max_flips noise seed\n"); return 2; }
    FILE *f = fopen(argv[1], "r");
    if (!f) { perror("cnf"); return 2; }
    int nvars, nclauses;
    if (fscanf(f, "%d %d", &nvars, &nclauses) != 2) return 2;
    int **clauses = malloc(sizeof(int *) * nclauses);
    int *lens = malloc(sizeof(int) * nclauses);
    for (int c = 0; c < nclauses; c++) {
        int len;
        if (fscanf(f, "%d", &len) != 1) return 2;
        lens[c] = len;
        clauses[c] = malloc(sizeof(int) * len);
        for (int j = 0; j < len; j++) {
            if (fscanf(f, "%d", &clauses[c][j]) != 1) return 2;
        }
    }
    fclose(f);

    int restarts = atoi(argv[2]);
    int max_flips = atoi(argv[3]);
    int noise = atoi(argv[4]);
    uint64_t seed = strtoull(argv[5], NULL, 10);

    unsigned char *assign = malloc(nvars);
    unsigned char *init = malloc(nvars);
    unsigned char *sat_before = malloc(nclauses);
    int *flips = malloc(sizeof(int) * max_flips);

    for (int r = 0; r < restarts; r++) {
        rng_state = seed + (uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL;
        if (rng_state == 0) rng_state = 1;
        for (int v = 0; v < nvars; v++) assign[v] = (unsigned char)(xorshift64() & 1);
        memcpy(init, assign, nvars);
        int nflips = 0;
        int success = 0;

        for (int step = 0; step < max_flips; step++) {
            int unsat_count = 0, chosen = -1;
            for (int c = 0; c < nclauses; c++) {
                sat_before[c] = (unsigned char)clause_sat(clauses[c], lens[c], assign);
                if (!sat_before[c]) {
                    unsat_count++;
                    if (randint(unsat_count) == 0) chosen = c;
                }
            }
            if (chosen == -1) { success = 1; break; }

            int clen = lens[chosen];
            int best_var = -1, best_break = INT_MAX;
            for (int j = 0; j < clen; j++) {
                int l = clauses[chosen][j];
                int v = (l > 0 ? l : -l) - 1;
                assign[v] ^= 1;
                int br = 0;
                for (int c = 0; c < nclauses; c++) {
                    if (sat_before[c] && !clause_sat(clauses[c], lens[c], assign)) br++;
                }
                assign[v] ^= 1;
                if (br < best_break) { best_break = br; best_var = v; }
            }
            int v;
            if (randint(100) < noise) {
                int l = clauses[chosen][randint(clen)];
                v = (l > 0 ? l : -l) - 1;
            } else {
                v = best_var;
            }
            assign[v] ^= 1;
            flips[nflips++] = v;
        }

        if (success) {
            printf("success %d %d\n", nflips, nvars);
            for (int v = 0; v < nvars; v++) putchar(init[v] ? '1' : '0');
            putchar('\n');
            for (int i = 0; i < nflips; i++) printf("%d%c", flips[i], i + 1 == nflips ? '\n' : ' ');
            if (nflips == 0) putchar('\n');
            return 0;
        }
    }
    printf("fail %d\n", nvars);
    return 1;
}
