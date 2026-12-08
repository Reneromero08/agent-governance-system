/*
 * build_corpus_and_baselines.c
 *
 * Generates the frozen multi-class zero-cheat 3-SAT benchmark corpus and runs
 * all 6 unrestricted-RAM SOTA baselines (CDCL_UIP, PROBSAT, WALKSAT_SKC,
 * CTDS_TOROCZKAI, DMM_BEARDEN, PRIOR_EXACT_PROD_S1), outputting machine-readable
 * JSON results + witness verification summary.
 */

#include "baselines_sota.h"
#include <sys/stat.h>
#include <sys/types.h>

static void ensure_dir(const char *path) {
    mkdir(path, 0755);
}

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

typedef struct {
    char id[128];
    char family[32];
    char path[512];
    int size_param;   /* n for 3sat/barthel/xorsat/unsat; bitlen (kp+kq) for factoring */
    int n;
    int m;
    int is_unsat;
    uint64_t N_fact;
    int kp, kq;
} BenchEntry;

static BenchEntry *entries = NULL;
static int n_entries = 0, cap_entries = 0;

static void add_entry(const BenchEntry *e) {
    if (n_entries >= cap_entries) {
        cap_entries = cap_entries ? cap_entries * 2 : 256;
        entries = (BenchEntry*)realloc(entries, (size_t)cap_entries * sizeof(BenchEntry));
    }
    entries[n_entries++] = *e;
}

static void generate_corpus(const char *corpus_dir) {
    ensure_dir(corpus_dir);
    char sub[512];
    snprintf(sub, sizeof(sub), "%s/unplanted_426", corpus_dir); ensure_dir(sub);
    snprintf(sub, sizeof(sub), "%s/barthel_426", corpus_dir); ensure_dir(sub);
    snprintf(sub, sizeof(sub), "%s/factoring_3sat", corpus_dir); ensure_dir(sub);
    snprintf(sub, sizeof(sub), "%s/xorsat_crit", corpus_dir); ensure_dir(sub);
    snprintf(sub, sizeof(sub), "%s/unsat_ctrl", corpus_dir); ensure_dir(sub);

    char man_path[512];
    snprintf(man_path, sizeof(man_path), "%s/manifest.csv", corpus_dir);
    FILE *mf = fopen(man_path, "w");
    fprintf(mf, "id,family,size_param,n,m,is_unsat,N_fact,kp,kq,rel_path\n");

    printf("[CORPUS] Generating and certifying multi-class zero-cheat 3-SAT benchmark corpus...\n");
    fflush(stdout);

    /* 1. Unplanted critical random 3-SAT (alpha = 4.26), CDCL-certified SAT */
    int unp_sizes[] = {50, 75, 100, 125, 150, 175};
    int unp_counts[] = {20, 20, 20, 20, 20, 10};
    uint64_t seed_counter = 100001ULL;
    for (int si = 0; si < 6; ++si) {
        int n = unp_sizes[si];
        int m = (int)llround(4.26 * (double)n);
        int found = 0, tried = 0;
        int8_t *tmp_a = (int8_t*)malloc((size_t)n);
        while (found < unp_counts[si]) {
            tried++;
            CNF cnf;
            gen_random_3sat(&cnf, n, m, seed_counter++);
            SolveResult r = solve_cdcl_uip(&cnf, tmp_a, 5.0, 0xCAFE0001ULL + seed_counter);
            if (r.solved && r.verified_unsat == 0) {
                char rel[256], full[512], id[128];
                snprintf(id, sizeof(id), "unp_n%d_i%02d", n, found);
                snprintf(rel, sizeof(rel), "unplanted_426/%s.cnf", id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                cnf_save_dimacs(&cnf, full);
                fprintf(mf, "%s,unplanted_426,%d,%d,%d,0,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
                found++;
            }
            cnf_free(&cnf);
        }
        free(tmp_a);
        printf("  unplanted_426 n=%d (m=%d): %d SAT certified (out of %d random draws)\n",
               n, m, found, tried);
        fflush(stdout);
    }

    /* 2. Barthel et al. (PRL 2002) quiet-planted glassy 3-SAT (alpha=4.26, p0=0.08)
     *    Verify statistical zero local magnetization bias on n=1500! */
    int bart_sizes[] = {100, 200, 400, 800, 1500};
    int bart_count = 15;
    for (int si = 0; si < 5; ++si) {
        int n = bart_sizes[si];
        int m = (int)llround(4.26 * (double)n);
        for (int i = 0; i < bart_count; ++i) {
            CNF cnf;
            gen_barthel_3sat(&cnf, n, m, 0.08, 2000000ULL + (uint64_t)n * 100ULL + (uint64_t)i);
            char rel[256], full[512], id[128];
            snprintf(id, sizeof(id), "barthel_n%d_i%02d", n, i);
            snprintf(rel, sizeof(rel), "barthel_426/%s.cnf", id);
            snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
            cnf_save_dimacs(&cnf, full);
            fprintf(mf, "%s,barthel_426,%d,%d,%d,0,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
            cnf_free(&cnf);
        }
        printf("  barthel_426 n=%d (m=%d): %d quiet-planted glassy instances written\n",
               n, m, bart_count);
    }

    /* Quick independent check of Barthel zero magnetization bias on n=2000 */
    {
        int n = 2000, m = (int)llround(4.26 * n);
        uint64_t rng = 9999991ULL;
        int8_t *planted = (int8_t*)malloc((size_t)n);
        for (int v = 0; v < n; ++v) planted[v] = (sat_rng_next(&rng) & 1) ? 1 : -1;
        /* Reproduce exact same RNG sequence as gen_barthel_3sat to verify planted satisfies & bias ~ 0 */
        CNF cnf;
        gen_barthel_3sat(&cnf, n, m, 0.08, 9999991ULL);
        int u_check = cnf_count_unsat(&cnf, planted);
        long long agree = 0, total = 0;
        for (int c = 0; c < cnf.m; ++c) {
            for (int j = 0; j < 3; ++j) {
                agree += (cnf.cl[c].sign[j] == planted[cnf.cl[c].var[j]]) ? 1 : -1;
                total++;
            }
        }
        printf("  [CHECK] Barthel n=2000: planted unsat=%d, mean literal bias=%+.5f (expected ~0.0000 +/- %.5f)\n",
               u_check, (double)agree / (double)total, 1.0 / sqrt((double)total));
        free(planted);
        cnf_free(&cnf);
    }

    /* 3. Factoring-as-3-SAT (Tseitin multiplier, public N only!) */
    int fact_k[] = {6, 8, 10, 12}; /* 12-bit, 16-bit, 20-bit, 24-bit semiprimes */
    int fact_cnt[] = {10, 10, 10, 8};
    uint64_t frng = 31415926535ULL;
    for (int si = 0; si < 4; ++si) {
        int k = fact_k[si];
        int bits = 2 * k;
        for (int i = 0; i < fact_cnt[si]; ++i) {
            uint64_t p, q;
            do {
                p = random_kbit_prime(k, &frng);
                q = random_kbit_prime(k, &frng);
            } while (p == q);
            uint64_t N = p * q;
            CNF cnf;
            gen_factoring_cnf(&cnf, N, k, k);
            /* Sanity check on first instance of each size via CDCL (only for small <=16 bit) */
            if (i == 0 && bits <= 16) {
                int8_t *tmp_a = (int8_t*)malloc((size_t)cnf.n);
                SolveResult sr = solve_cdcl_uip(&cnf, tmp_a, 5.0, 777);
                uint64_t rp = 0, rq = 0;
                int ok = sr.solved && cnf_verify_factoring(&cnf, tmp_a, N, k, k, &rp, &rq);
                printf("  [CHECK] Factoring %d-bit N=%llu: CDCL solved=%d, verified=%d (%llu * %llu = %llu, n=%d, m=%d)\n",
                       bits, (unsigned long long)N, sr.solved, ok,
                       (unsigned long long)rp, (unsigned long long)rq, (unsigned long long)(rp * rq),
                       cnf.n, cnf.m);
                free(tmp_a);
            }
            char rel[256], full[512], id[128];
            snprintf(id, sizeof(id), "fact_b%d_i%02d", bits, i);
            snprintf(rel, sizeof(rel), "factoring_3sat/%s.cnf", id);
            snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
            cnf_save_dimacs(&cnf, full);
            fprintf(mf, "%s,factoring_3sat,%d,%d,%d,0,%llu,%d,%d,%s\n",
                    id, bits, cnf.n, cnf.m, (unsigned long long)N, k, k, rel);
            cnf_free(&cnf);
        }
        printf("  factoring_3sat %d-bit (kp=%d, kq=%d): %d semiprime circuits written\n",
               bits, k, k, fact_cnt[si]);
    }

    /* 4. Critical 3-XOR-SAT (alpha_xor = 0.90 -> 4*m_xor clauses) */
    int xor_sizes[] = {50, 100, 200};
    int xor_cnt = 15;
    for (int si = 0; si < 3; ++si) {
        int n = xor_sizes[si];
        int m_xor = (int)llround(0.90 * (double)n);
        for (int i = 0; i < xor_cnt; ++i) {
            CNF cnf;
            gen_3xorsat_cnf(&cnf, n, m_xor, 4000000ULL + (uint64_t)n * 100ULL + (uint64_t)i);
            char rel[256], full[512], id[128];
            snprintf(id, sizeof(id), "xorsat_n%d_i%02d", n, i);
            snprintf(rel, sizeof(rel), "xorsat_crit/%s.cnf", id);
            snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
            cnf_save_dimacs(&cnf, full);
            fprintf(mf, "%s,xorsat_crit,%d,%d,%d,0,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
            cnf_free(&cnf);
        }
        printf("  xorsat_crit n=%d (m_xor=%d, m=%d): %d instances written\n",
               n, m_xor, 4 * m_xor, xor_cnt);
    }

    /* 5. Certified UNSAT controls (zero false positives allowed!) */
    int unsat_specs[2][3] = {{50, 213, 10}, {75, 375, 10}}; /* alpha=4.26 and alpha=5.0 */
    uint64_t useed = 5000001ULL;
    for (int si = 0; si < 2; ++si) {
        int n = unsat_specs[si][0], m = unsat_specs[si][1], cnt = unsat_specs[si][2];
        int found = 0;
        int8_t *tmp_a = (int8_t*)malloc((size_t)n);
        while (found < cnt) {
            CNF cnf;
            gen_random_3sat(&cnf, n, m, useed++);
            SolveResult r = solve_cdcl_uip(&cnf, tmp_a, 5.0, 0xDEAD0001ULL + useed);
            if (r.unsat_proven && !r.solved) {
                char rel[256], full[512], id[128];
                snprintf(id, sizeof(id), "unsat_n%d_i%02d", n, found);
                snprintf(rel, sizeof(rel), "unsat_ctrl/%s.cnf", id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                cnf_save_dimacs(&cnf, full);
                fprintf(mf, "%s,unsat_ctrl,%d,%d,%d,1,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
                found++;
            }
            cnf_free(&cnf);
        }
        free(tmp_a);
        printf("  unsat_ctrl n=%d (m=%d): %d UNSAT controls certified\n", n, m, found);
    }

    fclose(mf);
    printf("[CORPUS] Frozen manifest written to %s\n", man_path);
}

static void load_manifest(const char *corpus_dir) {
    char man_path[512];
    snprintf(man_path, sizeof(man_path), "%s/manifest.csv", corpus_dir);
    FILE *fp = fopen(man_path, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", man_path); exit(1); }
    char line[1024];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return; }
    while (fgets(line, sizeof(line), fp)) {
        BenchEntry e;
        memset(&e, 0, sizeof(e));
        char rel[256];
        unsigned long long nf = 0;
        if (sscanf(line, "%127[^,],%31[^,],%d,%d,%d,%d,%llu,%d,%d,%255s",
                   e.id, e.family, &e.size_param, &e.n, &e.m, &e.is_unsat,
                   &nf, &e.kp, &e.kq, rel) == 10) {
            e.N_fact = (uint64_t)nf;
            snprintf(e.path, sizeof(e.path), "%s/%s", corpus_dir, rel);
            add_entry(&e);
        }
    }
    fclose(fp);
}

typedef SolveResult (*SolverFn)(const CNF*, int8_t*, double, uint64_t);

typedef struct {
    const char *name;
    SolverFn fn;
} NamedSolver;

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static void run_all_baselines(const char *corpus_dir, const char *out_json, double timeout_sec, const char *only_solver) {
    load_manifest(corpus_dir);
    printf("[BASELINES] Loaded %d frozen benchmark instances. Per-instance timeout = %.2fs\n",
           n_entries, timeout_sec);

    NamedSolver solvers[] = {
        {"CDCL_UIP",            solve_cdcl_uip},
        {"PROBSAT",             solve_probsat},
        {"WALKSAT_SKC",         solve_walksat_skc},
        {"CTDS_TOROCZKAI",      solve_ctds_toroczkai},
        {"DMM_BEARDEN",         solve_dmm_bearden},
        {"PRIOR_EXACT_PROD_S1", solve_prior_exact_prod_s1},
    };
    int n_solvers = 6;

    FILE *jf = fopen(out_json, "w");
    fprintf(jf, "{\n  \"timeout_sec\": %.3f,\n  \"results\": [\n", timeout_sec);
    int first_json = 1;

    /* Group reporting: iterate by (family, size_param) */
    for (int s = 0; s < n_solvers; ++s) {
        if (only_solver && strcmp(solvers[s].name, only_solver) != 0) continue;
        printf("\n==================== BASELINE: %s ====================\n", solvers[s].name);
        printf("%-16s %6s | %8s | %10s | %10s | %10s | %s\n",
               "Family", "Size", "Solved", "MedTime(s)", "MedSteps", "AvgBestU", "Verify");
        fflush(stdout);

        int idx = 0;
        while (idx < n_entries) {
            const char *fam = entries[idx].family;
            int sz = entries[idx].size_param;
            int end = idx;
            while (end < n_entries && strcmp(entries[end].family, fam) == 0 && entries[end].size_param == sz) end++;
            int cnt = end - idx;

            double *times = (double*)malloc((size_t)cnt * sizeof(double));
            double *steps = (double*)malloc((size_t)cnt * sizeof(double));
            int solved_cnt = 0, unsat_proven_cnt = 0, false_pos = 0, fact_ok = 0;
            double sum_best_u = 0.0;

            for (int i = idx; i < end; ++i) {
                CNF cnf;
                if (cnf_load_dimacs(&cnf, entries[i].path) != 0) {
                    fprintf(stderr, "Failed to load %s\n", entries[i].path);
                    exit(1);
                }
                int8_t *assign = (int8_t*)calloc((size_t)cnf.n, 1);
                SolveResult r = solvers[s].fn(&cnf, assign, timeout_sec, 0x100001ULL + (uint64_t)i);

                int verified = 0;
                if (r.solved) {
                    int u = cnf_count_unsat(&cnf, assign);
                    if (u != 0 || entries[i].is_unsat) {
                        false_pos++;
                    } else if (strcmp(fam, "factoring_3sat") == 0) {
                        uint64_t rp = 0, rq = 0;
                        if (cnf_verify_factoring(&cnf, assign, entries[i].N_fact, entries[i].kp, entries[i].kq, &rp, &rq)) {
                            verified = 1;
                            fact_ok++;
                        } else {
                            false_pos++;
                        }
                    } else {
                        verified = 1;
                    }
                }
                if (verified) {
                    times[solved_cnt] = r.elapsed_sec;
                    steps[solved_cnt] = (double)r.steps;
                    solved_cnt++;
                }
                if (r.unsat_proven) unsat_proven_cnt++;
                sum_best_u += (double)r.best_unsat;

                if (!first_json) fprintf(jf, ",\n");
                first_json = 0;
                fprintf(jf, "    {\"solver\":\"%s\",\"id\":\"%s\",\"family\":\"%s\",\"size\":%d,\"n\":%d,\"m\":%d,\"is_unsat\":%d,\"solved\":%d,\"unsat_proven\":%d,\"false_pos\":%d,\"time_sec\":%.6f,\"steps\":%llu,\"best_unsat\":%d}",
                        solvers[s].name, entries[i].id, fam, sz, cnf.n, cnf.m, entries[i].is_unsat,
                        verified, r.unsat_proven, (r.solved && !verified) ? 1 : 0,
                        r.elapsed_sec, (unsigned long long)r.steps, r.best_unsat);

                free(assign);
                cnf_free(&cnf);
            }

            double med_t = -1.0, med_s = -1.0;
            if (solved_cnt > 0) {
                qsort(times, (size_t)solved_cnt, sizeof(double), cmp_dbl);
                qsort(steps, (size_t)solved_cnt, sizeof(double), cmp_dbl);
                med_t = times[solved_cnt / 2];
                med_s = steps[solved_cnt / 2];
            }
            char vmsg[64];
            if (entries[idx].is_unsat) {
                snprintf(vmsg, sizeof(vmsg), "FP=%d UNSAT=%d/%d", false_pos, unsat_proven_cnt, cnt);
            } else if (strcmp(fam, "factoring_3sat") == 0) {
                snprintf(vmsg, sizeof(vmsg), "FP=%d p*q=N:%d/%d", false_pos, fact_ok, solved_cnt);
            } else {
                snprintf(vmsg, sizeof(vmsg), "FP=%d", false_pos);
            }
            printf("%-16s %6d | %3d/%-4d | %10.5f | %10.0f | %10.2f | %s\n",
                   fam, sz, solved_cnt, cnt, med_t, med_s, sum_best_u / (double)cnt, vmsg);
            fflush(stdout);

            free(times); free(steps);
            idx = end;
        }
    }

    fprintf(jf, "\n  ]\n}\n");
    fclose(jf);
    printf("\n[BASELINES] All results saved to %s\n", out_json);
}

int main(int argc, char **argv) {
    const char *corpus_dir = "corpus";
    const char *out_json = "baselines_results.json";
    const char *only_solver = NULL;
    double timeout_sec = 0.5;
    int do_gen = 0, do_run = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--gen-corpus") == 0) do_gen = 1;
        else if (strcmp(argv[i], "--run-baselines") == 0) do_run = 1;
        else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) timeout_sec = atof(argv[++i]);
        else if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--solver") == 0 && i + 1 < argc) only_solver = argv[++i];
    }
    if (!do_gen && !do_run) { do_gen = 1; do_run = 1; }
    if (do_gen) generate_corpus(corpus_dir);
    if (do_run) run_all_baselines(corpus_dir, out_json, timeout_sec, only_solver);
    free(entries);
    return 0;
}
