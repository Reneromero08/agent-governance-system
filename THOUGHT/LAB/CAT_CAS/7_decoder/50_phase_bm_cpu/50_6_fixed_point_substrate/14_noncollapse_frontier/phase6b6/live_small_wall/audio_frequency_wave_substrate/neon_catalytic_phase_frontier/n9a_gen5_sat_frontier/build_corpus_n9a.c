/*
 * build_corpus_n9a.c
 *
 * Stage N9-A Frozen Zero-Cheat Benchmark Corpus Generator (134 instances):
 *   1. Factoring scaling (28 SAT): 16 fresh 32-bit (16x16) + 12 fresh 36-bit (18x18)
 *      semiprimes using exact N7 Tseitin multiplier CNF encoding (public N only).
 *   2. Sub-KS Spinodal Cliff (70 planted SAT, alpha=4.26):
 *      - n=1500: p0 in {0.140, 0.155, 0.170, 0.185} (10 each = 40)
 *      - n=800:  p0 in {0.170, 0.200, 0.250}        (10 each = 30)
 *      Statistical moments (bias ~ 0, mu2, mu3) verified; planted witnesses wiped.
 *   3. Crafted / Industrial-Style Controls (36 instances):
 *      - 10 Tseitin 3-regular expander graphs (n_v = 40,60,80,100,120: 5 SAT + 5 UNSAT)
 *      -  6 Pigeonhole Principle UNSAT controls (PHP(7,6)..PHP(12,11))
 *      - 10 Balanced-XOR-3SAT hybrids (n=300, 500: 50% 3-XOR + 50% zero-bias 3-SAT, SAT)
 *      - 10 Random 3-SAT UNSAT controls (n=140, 160, alpha=4.50, Kissat-4.0.4 certified)
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wextra -Werror \
 *       -I/tmp/opencode/kissat-build/src build_corpus_n9a.c \
 *       /tmp/opencode/kissat-build/build/libkissat.a -lm -o build_corpus_n9a
 */

#define _POSIX_C_SOURCE 200809L

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "n9a_common.h"
#pragma GCC diagnostic pop

#include "kissat.h"
#include <signal.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>

static void ensure_dir(const char *path) { mkdir(path, 0755); }

static int is_prime_u64(uint64_t x) {
    if (x < 2) return 0;
    if ((x & 1ULL) == 0) return x == 2;
    for (uint64_t d = 3; d * d <= x; d += 2) {
        if (x % d == 0) return 0;
    }
    return 1;
}

static uint64_t random_kbit_prime(int k, uint64_t *rng) {
    uint64_t lo = (1ULL << (k - 1)) | 1ULL;
    uint64_t mask = (1ULL << k) - 1ULL;
    while (1) {
        uint64_t cand = (sat_rng_next(rng) & mask) | lo | 1ULL;
        if (is_prime_u64(cand)) return cand;
    }
}

/* N7 32-bit semiprimes to guarantee 100% disjointness */
static int is_n7_semiprime(uint64_t N) {
    static const uint64_t n7_32[8] = {
        2296918577ULL, 2160255701ULL, 2462467537ULL, 3277404607ULL,
        1772417833ULL, 3506836253ULL, 2285122901ULL, 2594195111ULL
    };
    for (int i = 0; i < 8; ++i) if (N == n7_32[i]) return 1;
    return 0;
}

static kissat *volatile g_cert_kissat = NULL;
static void cert_alarm_handler(int sig) {
    (void)sig;
    kissat *s = g_cert_kissat;
    if (s != NULL) kissat_terminate(s);
}

static int kissat_check_cnf(const CNF *cnf, double timeout_sec) {
    kissat *s = kissat_init();
    kissat_set_option(s, "quiet", 1);
    kissat_reserve(s, cnf->n);
    for (int c = 0; c < cnf->m; ++c) {
        for (int p = cnf->cl_off[c]; p < cnf->cl_off[c + 1]; ++p) {
            kissat_add(s, lit_to_dimacs(cnf->cl_lits[p]));
        }
        kissat_add(s, 0);
    }
    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = cert_alarm_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGALRM, &sa, &old_sa);
    g_cert_kissat = s;

    struct itimerval it, zit;
    memset(&it, 0, sizeof(it));
    memset(&zit, 0, sizeof(zit));
    it.it_value.tv_sec = (time_t)timeout_sec;
    it.it_value.tv_usec = (suseconds_t)((timeout_sec - (double)it.it_value.tv_sec) * 1e6);
    setitimer(ITIMER_REAL, &it, NULL);

    int status = kissat_solve(s);

    setitimer(ITIMER_REAL, &zit, NULL);
    g_cert_kissat = NULL;
    sigaction(SIGALRM, &old_sa, NULL);
    kissat_release(s);
    return status;
}

static void generate_corpus_n9a(const char *corpus_dir) {
    ensure_dir(corpus_dir);
    static const char *subdirs[] = {
        "factoring_3sat",
        "spinodal_p140", "spinodal_p155", "spinodal_p170",
        "spinodal_p185", "spinodal_p200", "spinodal_p250",
        "tseitin_sat", "tseitin_unsat",
        "php_unsat", "xor3sat_hybrid", "unsat_rand3sat"
    };
    char sub[512];
    for (size_t i = 0; i < sizeof(subdirs) / sizeof(subdirs[0]); ++i) {
        snprintf(sub, sizeof(sub), "%s/%s", corpus_dir, subdirs[i]);
        ensure_dir(sub);
    }

    char man_path[512];
    snprintf(man_path, sizeof(man_path), "%s/manifest.csv", corpus_dir);
    FILE *mf = fopen(man_path, "w");
    if (!mf) { fprintf(stderr, "Cannot open %s\n", man_path); exit(1); }
    fprintf(mf, "id,family,size_param,n,m,is_unsat,N_fact,kp,kq,rel_path\n");

    printf("===========================================================================\n");
    printf("[CORPUS_N9A] Generating Frozen Zero-Cheat 134-Instance Benchmark Suite\n");
    printf("===========================================================================\n");
    fflush(stdout);

    int total_written = 0;

    /* 1. Factoring scaling: 16 fresh 32-bit + 12 fresh 36-bit semiprimes */
    {
        uint64_t frng = 0x9AFAC700001ULL;
        uint64_t seen_N[32];
        int n_seen = 0;
        static const int ks[2] = {16, 18};
        static const int cnts[2] = {16, 12};
        for (int si = 0; si < 2; ++si) {
            int k = ks[si], bits = 2 * k, cnt = cnts[si];
            int n_ex = 0, m_ex = 0;
            for (int i = 0; i < cnt; ++i) {
                uint64_t p, q, N;
                while (1) {
                    p = random_kbit_prime(k, &frng);
                    q = random_kbit_prime(k, &frng);
                    if (p == q) continue;
                    N = p * q;
                    if (is_n7_semiprime(N)) continue;
                    int dup = 0;
                    for (int j = 0; j < n_seen; ++j) if (seen_N[j] == N) { dup = 1; break; }
                    if (!dup) break;
                }
                seen_N[n_seen++] = N;
                CNF cnf;
                gen_factoring_cnf(&cnf, N, k, k);
                n_ex = cnf.n; m_ex = cnf.m;
                char id[128], rel[256], full[512];
                snprintf(id, sizeof(id), "fact_n9a_b%d_i%02d", bits, i);
                snprintf(rel, sizeof(rel), "factoring_3sat/%s.cnf", id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                cnf_save_dimacs(&cnf, full);
                fprintf(mf, "%s,factoring_3sat,%d,%d,%d,0,%llu,%d,%d,%s\n",
                        id, bits, cnf.n, cnf.m, (unsigned long long)N, k, k, rel);
                cnf_free(&cnf);
                total_written++;
            }
            printf("  factoring_3sat   %2d-bit (%dx%d): %2d fresh semiprimes written (n=%d, m=%d)\n",
                   bits, k, k, cnt, n_ex, m_ex);
            fflush(stdout);
        }
    }

    /* 2. Sub-KS Spinodal Cliff (70 planted SAT instances, alpha=4.26):
     *    n=1500: p0 = 0.140, 0.155, 0.170, 0.185 (10 each = 40)
     *    n=800:  p0 = 0.170, 0.200, 0.250        (10 each = 30) */
    {
        typedef struct { const char *fam; double p0; int n; int cnt; uint64_t tag; } SpSpec;
        static const SpSpec specs[7] = {
            {"spinodal_p140", 0.140, 1500, 10, 1},
            {"spinodal_p155", 0.155, 1500, 10, 2},
            {"spinodal_p170", 0.170, 1500, 10, 3},
            {"spinodal_p185", 0.185, 1500, 10, 4},
            {"spinodal_p170", 0.170,  800, 10, 5},
            {"spinodal_p200", 0.200,  800, 10, 6},
            {"spinodal_p250", 0.250,  800, 10, 7}
        };
        for (int si = 0; si < 7; ++si) {
            int n = specs[si].n, m = (int)llround(4.26 * (double)n);
            double p0 = specs[si].p0;
            long long sm1 = 0, tm1 = 0, sm2 = 0, tm2 = 0, sm3 = 0, tm3 = 0;
            int pfail = 0;
            for (int i = 0; i < specs[si].cnt; ++i) {
                uint64_t seed = 0x9A00000000ULL + specs[si].tag * 1000000ULL
                              + (uint64_t)n * 100ULL + (uint64_t)i;
                CNF cnf;
                gen_barthel_3sat(&cnf, n, m, p0, seed);

                /* Verify moments on hidden planted assignment then immediately wipe */
                uint64_t vr = seed;
                int8_t *pl = (int8_t*)malloc((size_t)n);
                for (int v = 0; v < n; ++v) pl[v] = (sat_rng_next(&vr) & 1) ? 1 : -1;
                if (cnf_count_unsat(&cnf, pl) != 0) pfail++;
                for (int c = 0; c < cnf.m; ++c) {
                    int p = cnf.cl_off[c];
                    int r0 = lit_sign(cnf.cl_lits[p])     * pl[lit_var(cnf.cl_lits[p])];
                    int r1 = lit_sign(cnf.cl_lits[p + 1]) * pl[lit_var(cnf.cl_lits[p + 1])];
                    int r2 = lit_sign(cnf.cl_lits[p + 2]) * pl[lit_var(cnf.cl_lits[p + 2])];
                    sm1 += (r0 + r1 + r2); tm1 += 3;
                    sm2 += (r0*r1 + r0*r2 + r1*r2); tm2 += 3;
                    sm3 += (r0 * r1 * r2); tm3 += 1;
                }
                memset(pl, 0, (size_t)n);
                free(pl);

                char id[128], rel[256], full[512];
                snprintf(id, sizeof(id), "%s_n%d_i%02d", specs[si].fam, n, i);
                snprintf(rel, sizeof(rel), "%s/%s.cnf", specs[si].fam, id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                cnf_save_dimacs(&cnf, full);
                fprintf(mf, "%s,%s,%d,%d,%d,0,0,0,0,%s\n", id, specs[si].fam, n, cnf.n, cnf.m, rel);
                cnf_free(&cnf);
                total_written++;
            }
            double em1 = (double)sm1 / (double)tm1, se1 = 1.0 / sqrt((double)tm1);
            double em2 = (double)sm2 / (double)tm2, th2 = -(1.0 - 4.0 * p0) / 3.0;
            double em3 = (double)sm3 / (double)tm3, th3 = 4.0 * p0;
            printf("  %-14s n=%4d (p0=%.3f): %2d inst | pfail=%d | bias=%+.5f (z=%+.2f) | mu2=%+.4f (%+.4f) | mu3=%+.4f (%+.4f)\n",
                   specs[si].fam, n, p0, specs[si].cnt, pfail, em1, em1 / se1, em2, th2, em3, th3);
            fflush(stdout);
        }
    }

    /* 3A. Tseitin 3-regular expander graphs (n_v = 40,60,80,100,120: 5 SAT + 5 UNSAT) */
    {
        static const int nvs[5] = {40, 60, 80, 100, 120};
        for (int odd = 0; odd <= 1; ++odd) {
            const char *fam = odd ? "tseitin_unsat" : "tseitin_sat";
            for (int si = 0; si < 5; ++si) {
                int nv = nvs[si];
                uint64_t seed = 0x9A75E00000ULL + (uint64_t)odd * 100000ULL + (uint64_t)nv * 100ULL + (uint64_t)si;
                CNF cnf;
                gen_tseitin_3reg_expander(&cnf, nv, odd, seed);
                char id[128], rel[256], full[512];
                snprintf(id, sizeof(id), "%s_v%d", fam, nv);
                snprintf(rel, sizeof(rel), "%s/%s.cnf", fam, id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                cnf_save_dimacs(&cnf, full);
                fprintf(mf, "%s,%s,%d,%d,%d,%d,0,0,0,%s\n", id, fam, nv, cnf.n, cnf.m, odd, rel);
                cnf_free(&cnf);
                total_written++;
            }
            printf("  %-14s (n_v=40..120):  5 connected 3-regular expanders written (is_unsat=%d)\n", fam, odd);
            fflush(stdout);
        }
    }

    /* 3B. Pigeonhole Principle UNSAT controls: PHP(7,6)..PHP(12,11) (6 instances) */
    {
        static const int p_list[6] = {7, 8, 9, 10, 11, 12};
        for (int i = 0; i < 6; ++i) {
            int P = p_list[i], H = P - 1;
            CNF cnf;
            gen_php_cnf(&cnf, P, H);
            char id[128], rel[256], full[512];
            snprintf(id, sizeof(id), "php_%d_%d", P, H);
            snprintf(rel, sizeof(rel), "php_unsat/%s.cnf", id);
            snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
            cnf_save_dimacs(&cnf, full);
            fprintf(mf, "%s,php_unsat,%d,%d,%d,1,0,0,0,%s\n", id, P, cnf.n, cnf.m, rel);
            cnf_free(&cnf);
            total_written++;
        }
        printf("  php_unsat      PHP(7,6)..PHP(12,11): 6 canonical UNSAT controls written\n");
        fflush(stdout);
    }

    /* 3C. Balanced-XOR-3SAT hybrids (n=300, 500, 5 each = 10 SAT instances) */
    {
        static const int h_sizes[2] = {300, 500};
        for (int si = 0; si < 2; ++si) {
            int n = h_sizes[si];
            for (int i = 0; i < 5; ++i) {
                uint64_t seed = 0x9A80B00000ULL + (uint64_t)n * 100ULL + (uint64_t)i;
                CNF cnf;
                gen_balanced_xor_3sat(&cnf, n, seed);
                /* Verify planted SAT & wipe */
                uint64_t vr = seed;
                int8_t *pl = (int8_t*)malloc((size_t)n);
                for (int v = 0; v < n; ++v) pl[v] = (sat_rng_next(&vr) & 1) ? 1 : -1;
                if (cnf_count_unsat(&cnf, pl) != 0) {
                    fprintf(stderr, "ERROR: balanced_xor_3sat planted check failed!\n");
                    exit(1);
                }
                memset(pl, 0, (size_t)n);
                free(pl);

                char id[128], rel[256], full[512];
                snprintf(id, sizeof(id), "xor3sat_n%d_i%02d", n, i);
                snprintf(rel, sizeof(rel), "xor3sat_hybrid/%s.cnf", id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                cnf_save_dimacs(&cnf, full);
                fprintf(mf, "%s,xor3sat_hybrid,%d,%d,%d,0,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
                cnf_free(&cnf);
                total_written++;
            }
            printf("  xor3sat_hybrid n=%4d (m=%4d, 50%% 3-XOR + 50%% 3-SAT): 5 SAT instances written\n",
                   n, 4 * n);
            fflush(stdout);
        }
    }

    /* 3D. Random 3-SAT UNSAT controls (n=140, 160, 5 each = 10 Kissat-certified UNSAT) */
    {
        static const int u_sizes[2] = {140, 160};
        uint64_t useed = 0x9ADEAD0001ULL;
        for (int si = 0; si < 2; ++si) {
            int n = u_sizes[si];
            int m = (int)llround(4.50 * (double)n);
            int found = 0, tried = 0;
            while (found < 5) {
                tried++;
                CNF cnf;
                gen_random_3sat(&cnf, n, m, useed++);
                int st = kissat_check_cnf(&cnf, 10.0);
                if (st == 20) {
                    char id[128], rel[256], full[512];
                    snprintf(id, sizeof(id), "unsat_n%d_i%02d", n, found);
                    snprintf(rel, sizeof(rel), "unsat_rand3sat/%s.cnf", id);
                    snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                    cnf_save_dimacs(&cnf, full);
                    fprintf(mf, "%s,unsat_rand3sat,%d,%d,%d,1,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
                    found++;
                    total_written++;
                }
                cnf_free(&cnf);
            }
            printf("  unsat_rand3sat n=%4d (m=%4d): %d Kissat-4.0.4 certified UNSAT out of %d draws\n",
                   n, m, found, tried);
            fflush(stdout);
        }
    }

    fclose(mf);
    printf("===========================================================================\n");
    printf("[CORPUS_N9A] Frozen %d-instance manifest written to %s\n", total_written, man_path);
    printf("===========================================================================\n");
}

int main(int argc, char **argv) {
    const char *corpus_dir = "corpus_n9a";
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
    }
    generate_corpus_n9a(corpus_dir);
    return 0;
}
