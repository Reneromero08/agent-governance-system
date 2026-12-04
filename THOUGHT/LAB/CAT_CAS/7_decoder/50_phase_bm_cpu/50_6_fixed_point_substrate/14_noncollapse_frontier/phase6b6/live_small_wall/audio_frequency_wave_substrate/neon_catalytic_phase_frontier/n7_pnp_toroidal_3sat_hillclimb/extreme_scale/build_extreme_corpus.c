/*
 * build_extreme_corpus.c
 *
 * Generates and freezes the Extreme-Scale Torture Corpus (../corpus_extreme/)
 * with the exact same manifest.csv schema as ../corpus/manifest.csv, and runs
 * SOTA baselines via ../bench_harness.h with zero witness leakage and exact
 * mechanical verification.
 *
 * Extreme Corpus Composition (139 instances = 129 SAT + 10 UNSAT):
 *   1. unplanted_426 : n = 200, 250, 300 (15 each = 45), alpha=4.26, PROBSAT<=0.5s certified SAT
 *   2. barthel_426   : n = 1500, 3000, 5000 (10 each = 30), alpha=4.26, p0=0.08, zero local bias
 *   3. factoring_3sat: 24-bit, 28-bit, 32-bit (8 each = 24), balanced k x k distinct primes, public N only
 *   4. xorsat_crit   : n = 300, 500, 1000 (10 each = 30), alpha_xor=0.90 (4*m_xor clauses)
 *   5. unsat_ctrl    : n = 100, m = 450 (alpha=4.50, 10 instances), CDCL-certified UNSAT
 */

#include "../baselines_sota.h"
#include "../bench_harness.h"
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

/* Sanity-only circuit satisfiability verifier for large factoring CNFs during generation:
 * Copies cnf, appends temporary unit clauses fixing (p, q) bits, runs CDCL (pure unit prop),
 * checks 0-UNSAT and p*q==N on the ORIGINAL unmodified cnf, and immediately frees everything. */
static int verify_factoring_circuit_sat(const CNF *cnf, uint64_t p, uint64_t q,
                                        uint64_t N, int kp, int kq) {
    CNF aug;
    memset(&aug, 0, sizeof(aug));
    aug.n = cnf->n;
    aug.m = cnf->m + kp + kq;
    aug.cl = (Clause*)calloc((size_t)aug.m, sizeof(Clause));
    memcpy(aug.cl, cnf->cl, (size_t)cnf->m * sizeof(Clause));
    int ci = cnf->m;
    for (int i = 0; i < kp; ++i) {
        aug.cl[ci].var[0] = i;
        aug.cl[ci].sign[0] = ((p >> i) & 1ULL) ? 1 : -1;
        aug.cl[ci].len = 1;
        ci++;
    }
    for (int j = 0; j < kq; ++j) {
        aug.cl[ci].var[0] = kp + j;
        aug.cl[ci].sign[0] = ((q >> j) & 1ULL) ? 1 : -1;
        aug.cl[ci].len = 1;
        ci++;
    }
    cnf_build_index(&aug);

    int8_t *tmp_a = (int8_t*)calloc((size_t)cnf->n, 1);
    SolveResult sr = solve_cdcl_uip(&aug, tmp_a, 2.0, 0xFAC70001ULL);
    uint64_t rp = 0, rq = 0;
    int ok = sr.solved && cnf_verify_factoring(cnf, tmp_a, N, kp, kq, &rp, &rq);
    memset(tmp_a, 0, (size_t)cnf->n);
    free(tmp_a);
    cnf_free(&aug);
    return ok;
}

static void generate_extreme_corpus(const char *corpus_dir) {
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
    if (!mf) {
        fprintf(stderr, "Cannot open %s for writing\n", man_path);
        exit(1);
    }
    fprintf(mf, "id,family,size_param,n,m,is_unsat,N_fact,kp,kq,rel_path\n");

    printf("[EXTREME CORPUS] Generating and freezing Extreme-Scale Torture Corpus in %s...\n", corpus_dir);
    fflush(stdout);

    int total_sat = 0, total_unsat = 0;

    /* 1. Unplanted critical random 3-SAT (alpha = 4.26), PROBSAT <= 0.5s certified SAT */
    {
        int unp_sizes[] = {200, 250, 300};
        int unp_counts[] = {15, 15, 15};
        uint64_t seed_counter = 81000001ULL;
        for (int si = 0; si < 3; ++si) {
            int n = unp_sizes[si];
            int m = (int)llround(4.26 * (double)n);
            int target = unp_counts[si];
            int found = 0, tried = 0;
            double *cert_times = (double*)malloc((size_t)target * sizeof(double));
            int8_t *tmp_a = (int8_t*)malloc((size_t)n);
            while (found < target) {
                tried++;
                CNF cnf;
                gen_random_3sat(&cnf, n, m, seed_counter++);
                SolveResult r = solve_probsat(&cnf, tmp_a, 0.5, 0xCAFE8001ULL + seed_counter);
                if (r.solved && r.verified_unsat == 0 && cnf_count_unsat(&cnf, tmp_a) == 0) {
                    /* Discard witness immediately after 0-UNSAT verification */
                    memset(tmp_a, 0, (size_t)n);
                    char rel[256], full[512], id[128];
                    snprintf(id, sizeof(id), "unp_n%d_i%02d", n, found);
                    snprintf(rel, sizeof(rel), "unplanted_426/%s.cnf", id);
                    snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                    if (cnf_save_dimacs(&cnf, full) != 0) {
                        fprintf(stderr, "Failed to write %s\n", full);
                        exit(1);
                    }
                    fprintf(mf, "%s,unplanted_426,%d,%d,%d,0,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
                    cert_times[found] = r.elapsed_sec;
                    found++;
                    total_sat++;
                }
                cnf_free(&cnf);
            }
            qsort(cert_times, (size_t)found, sizeof(double), harness_cmp_dbl);
            double med_ct = cert_times[found / 2];
            double max_ct = cert_times[found - 1];
            printf("  unplanted_426 n=%d (m=%d): %d SAT certified out of %d draws (accept=%.1f%%, PROBSAT med=%.4fs max=%.4fs)\n",
                   n, m, found, tried, 100.0 * (double)found / (double)tried, med_ct, max_ct);
            fflush(stdout);
            free(cert_times);
            free(tmp_a);
        }
    }

    /* 2. Barthel et al. (PRL 2002) quiet-planted glassy 3-SAT (alpha=4.26, p0=0.08) */
    {
        int bart_sizes[] = {1500, 3000, 5000};
        int bart_count = 10;
        for (int si = 0; si < 3; ++si) {
            int n = bart_sizes[si];
            int m = (int)llround(4.26 * (double)n);
            long long pooled_agree = 0, pooled_total = 0;
            int min_u = 0, max_u = 0;
            for (int i = 0; i < bart_count; ++i) {
                uint64_t seed = 82000000ULL + (uint64_t)n * 1000ULL + (uint64_t)i;
                CNF cnf;
                gen_barthel_3sat(&cnf, n, m, 0.08, seed);

                if (n == 5000) {
                    /* Independent zero-bias check on n=5000: reproduce discarded planted vector
                     * from the same RNG prefix, check 0-UNSAT & mean literal bias, then wipe/free. */
                    uint64_t chk_rng = seed;
                    int8_t *planted = (int8_t*)malloc((size_t)n);
                    for (int v = 0; v < n; ++v) planted[v] = (sat_rng_next(&chk_rng) & 1) ? 1 : -1;
                    int u_chk = cnf_count_unsat(&cnf, planted);
                    if (i == 0 || u_chk < min_u) min_u = u_chk;
                    if (i == 0 || u_chk > max_u) max_u = u_chk;
                    long long agree = 0, total = 0;
                    for (int c = 0; c < cnf.m; ++c) {
                        for (int j = 0; j < 3; ++j) {
                            agree += (cnf.cl[c].sign[j] == planted[cnf.cl[c].var[j]]) ? 1 : -1;
                            total++;
                        }
                    }
                    pooled_agree += agree;
                    pooled_total += total;
                    if (i == 0) {
                        printf("  [CHECK] Barthel n=5000 i00: planted unsat=%d, mean literal bias=%+.5f (expected ~0.0000 +/- %.5f)\n",
                               u_chk, (double)agree / (double)total, 1.0 / sqrt((double)total));
                    }
                    memset(planted, 0, (size_t)n);
                    free(planted);
                }

                char rel[256], full[512], id[128];
                snprintf(id, sizeof(id), "barthel_n%d_i%02d", n, i);
                snprintf(rel, sizeof(rel), "barthel_426/%s.cnf", id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                if (cnf_save_dimacs(&cnf, full) != 0) {
                    fprintf(stderr, "Failed to write %s\n", full);
                    exit(1);
                }
                fprintf(mf, "%s,barthel_426,%d,%d,%d,0,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
                total_sat++;
                cnf_free(&cnf);
            }
            printf("  barthel_426 n=%d (m=%d): %d quiet-planted glassy instances written\n",
                   n, m, bart_count);
            if (n == 5000) {
                printf("  [CHECK] Barthel n=5000 pooled (%d instances, %lld lits): unsat_range=[%d,%d], mean literal bias=%+.5f (expected ~0.0000 +/- %.5f)\n",
                       bart_count, pooled_total, min_u, max_u,
                       (double)pooled_agree / (double)pooled_total,
                       1.0 / sqrt((double)pooled_total));
            }
            fflush(stdout);
        }
    }

    /* 3. Factoring-as-3-SAT (Tseitin multiplier, public N only, balanced k x k distinct primes) */
    {
        int fact_k[] = {12, 14, 16}; /* 24-bit, 28-bit, 32-bit semiprimes */
        int fact_cnt[] = {8, 8, 8};
        uint64_t frng = 2718281828459045ULL;
        for (int si = 0; si < 3; ++si) {
            int k = fact_k[si];
            int bits = 2 * k;
            int cnt = fact_cnt[si];
            uint64_t used_N[32];
            int n_used = 0;
            int cdcl_ok = 0, sat_ok = 0;
            int sample_n = 0, sample_m = 0;
            for (int i = 0; i < cnt; ++i) {
                uint64_t p, q, N;
                int dup;
                do {
                    p = random_kbit_prime(k, &frng);
                    q = random_kbit_prime(k, &frng);
                    N = p * q;
                    dup = (p == q);
                    for (int u = 0; !dup && u < n_used; ++u) {
                        if (used_N[u] == N) dup = 1;
                    }
                } while (dup);
                used_N[n_used++] = N;

                CNF cnf;
                gen_factoring_cnf(&cnf, N, k, k);
                sample_n = cnf.n;
                sample_m = cnf.m;

                if (bits == 24) {
                    /* Verify on 24-bit that CDCL_UIP recovers p * q == N with ZERO hint */
                    int8_t *tmp_a = (int8_t*)calloc((size_t)cnf.n, 1);
                    SolveResult sr = solve_cdcl_uip(&cnf, tmp_a, 5.0, 77700ULL + (uint64_t)i);
                    uint64_t rp = 0, rq = 0;
                    int ok = sr.solved && cnf_verify_factoring(&cnf, tmp_a, N, k, k, &rp, &rq);
                    if (ok) cdcl_ok++;
                    if (i == 0 || !ok) {
                        printf("  [CHECK] Factoring 24-bit i%02d N=%llu: CDCL solved=%d verified=%d (%llu * %llu = %llu, time=%.4fs, n=%d, m=%d)\n",
                               i, (unsigned long long)N, sr.solved, ok,
                               (unsigned long long)rp, (unsigned long long)rq,
                               (unsigned long long)(rp * rq), sr.elapsed_sec, cnf.n, cnf.m);
                    }
                    free(tmp_a);
                    if (!ok) {
                        fprintf(stderr, "FATAL: 24-bit factoring CDCL check failed on N=%llu!\n",
                                (unsigned long long)N);
                        exit(1);
                    }
                    sat_ok++;
                } else {
                    int ok = verify_factoring_circuit_sat(&cnf, p, q, N, k, k);
                    if (ok) sat_ok++;
                    if (!ok) {
                        fprintf(stderr, "FATAL: %d-bit factoring circuit SAT check failed on N=%llu!\n",
                                bits, (unsigned long long)N);
                        exit(1);
                    }
                }

                char rel[256], full[512], id[128];
                snprintf(id, sizeof(id), "fact_b%d_i%02d", bits, i);
                snprintf(rel, sizeof(rel), "factoring_3sat/%s.cnf", id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                if (cnf_save_dimacs(&cnf, full) != 0) {
                    fprintf(stderr, "Failed to write %s\n", full);
                    exit(1);
                }
                fprintf(mf, "%s,factoring_3sat,%d,%d,%d,0,%llu,%d,%d,%s\n",
                        id, bits, cnf.n, cnf.m, (unsigned long long)N, k, k, rel);
                total_sat++;
                cnf_free(&cnf);
            }
            if (bits == 24) {
                printf("  factoring_3sat %d-bit (kp=%d, kq=%d, n=%d, m=%d): %d semiprimes written (CDCL_UIP zero-hint p*q==N verified: %d/%d)\n",
                       bits, k, k, sample_n, sample_m, cnt, cdcl_ok, cnt);
            } else {
                printf("  factoring_3sat %d-bit (kp=%d, kq=%d, n=%d, m=%d): %d semiprimes written (circuit satisfiability verified: %d/%d)\n",
                       bits, k, k, sample_n, sample_m, cnt, sat_ok, cnt);
            }
            fflush(stdout);
        }
    }

    /* 4. Critical 3-XOR-SAT (alpha_xor = 0.90 -> 4*m_xor clauses) */
    {
        int xor_sizes[] = {300, 500, 1000};
        int xor_cnt = 10;
        for (int si = 0; si < 3; ++si) {
            int n = xor_sizes[si];
            int m_xor = (int)llround(0.90 * (double)n);
            for (int i = 0; i < xor_cnt; ++i) {
                uint64_t seed = 84000000ULL + (uint64_t)n * 1000ULL + (uint64_t)i;
                CNF cnf;
                gen_3xorsat_cnf(&cnf, n, m_xor, seed);
                char rel[256], full[512], id[128];
                snprintf(id, sizeof(id), "xorsat_n%d_i%02d", n, i);
                snprintf(rel, sizeof(rel), "xorsat_crit/%s.cnf", id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                if (cnf_save_dimacs(&cnf, full) != 0) {
                    fprintf(stderr, "Failed to write %s\n", full);
                    exit(1);
                }
                fprintf(mf, "%s,xorsat_crit,%d,%d,%d,0,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
                total_sat++;
                cnf_free(&cnf);
            }
            printf("  xorsat_crit n=%d (m_xor=%d, m=%d): %d instances written\n",
                   n, m_xor, 4 * m_xor, xor_cnt);
            fflush(stdout);
        }
    }

    /* 5. Certified UNSAT controls (n=100, m=450, alpha=4.50, 10 CDCL-certified UNSAT) */
    {
        int n = 100, m = 450, target = 10;
        uint64_t useed = 85000001ULL;
        int found = 0, tried = 0;
        int8_t *tmp_a = (int8_t*)malloc((size_t)n);
        while (found < target) {
            tried++;
            CNF cnf;
            gen_random_3sat(&cnf, n, m, useed++);
            SolveResult r = solve_cdcl_uip(&cnf, tmp_a, 5.0, 0xDEAD8001ULL + useed);
            if (r.unsat_proven && !r.solved) {
                char rel[256], full[512], id[128];
                snprintf(id, sizeof(id), "unsat_n%d_i%02d", n, found);
                snprintf(rel, sizeof(rel), "unsat_ctrl/%s.cnf", id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                if (cnf_save_dimacs(&cnf, full) != 0) {
                    fprintf(stderr, "Failed to write %s\n", full);
                    exit(1);
                }
                fprintf(mf, "%s,unsat_ctrl,%d,%d,%d,1,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
                found++;
                total_unsat++;
            }
            cnf_free(&cnf);
        }
        free(tmp_a);
        printf("  unsat_ctrl n=%d (m=%d, alpha=4.50): %d CDCL-certified UNSAT controls written (out of %d draws)\n",
               n, m, found, tried);
        fflush(stdout);
    }

    fclose(mf);
    printf("[EXTREME CORPUS] Frozen manifest written to %s (total=%d: %d SAT + %d UNSAT)\n",
           man_path, total_sat + total_unsat, total_sat, total_unsat);
    fflush(stdout);
}

int main(int argc, char **argv) {
    const char *corpus_dir = "../corpus_extreme";
    const char *out_json = "../logs/extreme_baselines.json";
    const char *witness_jsonl = NULL;
    const char *only_solver = NULL;
    const char *only_family = NULL;
    double timeout_sec = 2.0;
    int do_gen = 0, do_run = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--gen-corpus") == 0) do_gen = 1;
        else if (strcmp(argv[i], "--run-baselines") == 0) do_run = 1;
        else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) timeout_sec = atof(argv[++i]);
        else if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--witnesses") == 0 && i + 1 < argc) witness_jsonl = argv[++i];
        else if (strcmp(argv[i], "--solver") == 0 && i + 1 < argc) only_solver = argv[++i];
        else if (strcmp(argv[i], "--family") == 0 && i + 1 < argc) only_family = argv[++i];
    }
    if (!do_gen && !do_run) { do_gen = 1; do_run = 1; }

    if (do_gen) {
        generate_extreme_corpus(corpus_dir);
    }

    if (do_run) {
        HarnessSolver solvers[] = {
            {"CDCL_UIP",            solve_cdcl_uip},
            {"PROBSAT",             solve_probsat},
            {"WALKSAT_SKC",         solve_walksat_skc},
            {"DMM_BEARDEN",         solve_dmm_bearden},
            {"CTDS_TOROCZKAI",      solve_ctds_toroczkai},
            {"PRIOR_EXACT_PROD_S1", solve_prior_exact_prod_s1},
        };
        int n_solvers = only_solver ? 6 : 4;
        return harness_run_suite(corpus_dir, out_json, witness_jsonl, timeout_sec,
                                 solvers, n_solvers, only_solver, only_family);
    }
    return 0;
}
