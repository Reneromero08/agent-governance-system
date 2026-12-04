/*
 * bench_harness.h - Shared zero-cheat benchmark runner for all Gen-1/Gen-2/Gen-3
 * continuous-phase / holographic / toroidal / GF(2) 3-SAT solver families.
 *
 * Guarantees identical corpus loading, identical wall-clock timeout, identical
 * 0-UNSAT & factoring p*q==N verification, and saves every witness to JSONL
 * for independent Python verification (verify_n7.py).
 */

#ifndef CATCAS_BENCH_HARNESS_H
#define CATCAS_BENCH_HARNESS_H

#include "sat_common.h"

typedef struct {
    char id[128];
    char family[32];
    char path[512];
    int size_param;
    int n;
    int m;
    int is_unsat;
    uint64_t N_fact;
    int kp, kq;
} HarnessEntry;

typedef SolveResult (*HarnessSolverFn)(const CNF*, int8_t*, double, uint64_t);

typedef struct {
    const char *name;
    HarnessSolverFn fn;
} HarnessSolver;

static int harness_cmp_dbl(const void *a, const void *b) {
    double da = *(const double*)a, db = *(const double*)b;
    return (da < db) ? -1 : ((da > db) ? 1 : 0);
}

static HarnessEntry *harness_load_manifest(const char *corpus_dir, int *out_count) {
    char man_path[512];
    snprintf(man_path, sizeof(man_path), "%s/manifest.csv", corpus_dir);
    FILE *fp = fopen(man_path, "r");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", man_path); exit(1); }
    HarnessEntry *arr = NULL;
    int cnt = 0, cap = 0;
    char line[1024];
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); *out_count = 0; return NULL; }
    while (fgets(line, sizeof(line), fp)) {
        HarnessEntry e;
        memset(&e, 0, sizeof(e));
        char rel[256];
        unsigned long long nf = 0;
        if (sscanf(line, "%127[^,],%31[^,],%d,%d,%d,%d,%llu,%d,%d,%255s",
                   e.id, e.family, &e.size_param, &e.n, &e.m, &e.is_unsat,
                   &nf, &e.kp, &e.kq, rel) == 10) {
            e.N_fact = (uint64_t)nf;
            snprintf(e.path, sizeof(e.path), "%s/%s", corpus_dir, rel);
            if (cnt >= cap) {
                cap = cap ? cap * 2 : 256;
                arr = (HarnessEntry*)realloc(arr, (size_t)cap * sizeof(HarnessEntry));
            }
            arr[cnt++] = e;
        }
    }
    fclose(fp);
    *out_count = cnt;
    return arr;
}

static int harness_run_suite(const char *corpus_dir, const char *out_json,
                             const char *witness_jsonl, double timeout_sec,
                             const HarnessSolver *solvers, int n_solvers,
                             const char *only_solver, const char *only_family) {
    int n_entries = 0;
    HarnessEntry *entries = harness_load_manifest(corpus_dir, &n_entries);
    printf("[HARNESS] Loaded %d instances from %s (timeout=%.2fs)\n",
           n_entries, corpus_dir, timeout_sec);

    FILE *jf = fopen(out_json, "w");
    if (!jf) { fprintf(stderr, "Cannot open %s\n", out_json); free(entries); return 1; }
    FILE *wf = witness_jsonl ? fopen(witness_jsonl, "w") : NULL;
    fprintf(jf, "{\n  \"timeout_sec\": %.3f,\n  \"results\": [\n", timeout_sec);
    int first_json = 1;

    for (int s = 0; s < n_solvers; ++s) {
        if (only_solver && strcmp(solvers[s].name, only_solver) != 0) continue;
        printf("\n==================== SOLVER: %s ====================\n", solvers[s].name);
        printf("%-16s %6s | %8s | %10s | %10s | %10s | %s\n",
               "Family", "Size", "Solved", "MedTime(s)", "MedSteps", "AvgBestU", "Verify");
        fflush(stdout);

        int idx = 0;
        while (idx < n_entries) {
            const char *fam = entries[idx].family;
            int sz = entries[idx].size_param;
            int end = idx;
            while (end < n_entries && strcmp(entries[end].family, fam) == 0 && entries[end].size_param == sz) end++;
            if (only_family && strcmp(fam, only_family) != 0) { idx = end; continue; }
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
                    if (wf) {
                        fprintf(wf, "{\"solver\":\"%s\",\"id\":\"%s\",\"assign\":\"", solvers[s].name, entries[i].id);
                        for (int v = 0; v < cnf.n; ++v) fputc(assign[v] > 0 ? '+' : '-', wf);
                        fprintf(wf, "\"}\n");
                    }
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
                qsort(times, (size_t)solved_cnt, sizeof(double), harness_cmp_dbl);
                qsort(steps, (size_t)solved_cnt, sizeof(double), harness_cmp_dbl);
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
    if (wf) fclose(wf);
    free(entries);
    return 0;
}

#endif /* CATCAS_BENCH_HARNESS_H */
