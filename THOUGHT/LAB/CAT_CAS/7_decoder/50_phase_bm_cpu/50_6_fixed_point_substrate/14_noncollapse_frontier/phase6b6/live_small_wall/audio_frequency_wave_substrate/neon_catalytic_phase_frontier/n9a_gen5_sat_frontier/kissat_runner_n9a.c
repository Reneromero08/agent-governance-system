/*
 * kissat_runner_n9a.c
 *
 * Stage N9-A External SOTA Control: Real Kissat 4.0.4 (linked via libkissat.a)
 * using our arbitrary-clause-length n9a_common.h (no length-3 truncation on PHP!).
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wextra -Werror \
 *       -I/tmp/opencode/kissat-build/src kissat_runner_n9a.c \
 *       /tmp/opencode/kissat-build/build/libkissat.a -lm -o kissat_runner_n9a
 */

#define _POSIX_C_SOURCE 200809L

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "n9a_common.h"
#pragma GCC diagnostic pop

#include "kissat.h"
#include <signal.h>
#include <sys/time.h>

static kissat *volatile g_active_kissat = NULL;
static volatile sig_atomic_t g_kissat_timed_out = 0;

static void kissat_sigalrm_handler(int sig) {
    (void)sig;
    g_kissat_timed_out = 1;
    kissat *s = g_active_kissat;
    if (s != NULL) kissat_terminate(s);
}

static SolveResult solve_kissat_default(const CNF *cnf, int8_t *out_assign,
                                        double timeout_sec, uint64_t seed) {
    (void)seed;
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    double t0 = sat_now_sec();

    kissat *solver = kissat_init();
    kissat_set_option(solver, "quiet", 1);
    kissat_reserve(solver, cnf->n);

    for (int c = 0; c < cnf->m; ++c) {
        for (int p = cnf->cl_off[c]; p < cnf->cl_off[c + 1]; ++p) {
            kissat_add(solver, lit_to_dimacs(cnf->cl_lits[p]));
        }
        kissat_add(solver, 0);
    }

    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = kissat_sigalrm_handler;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGALRM, &sa, &old_sa);

    g_kissat_timed_out = 0;
    g_active_kissat = solver;

    struct itimerval it, zit;
    memset(&it, 0, sizeof(it));
    memset(&zit, 0, sizeof(zit));
    double rem = timeout_sec - (sat_now_sec() - t0);
    if (rem < 1e-4) rem = 1e-4;
    it.it_value.tv_sec = (time_t)rem;
    it.it_value.tv_usec = (suseconds_t)((rem - (double)it.it_value.tv_sec) * 1e6);
    if (it.it_value.tv_sec == 0 && it.it_value.tv_usec < 100) it.it_value.tv_usec = 100;
    setitimer(ITIMER_REAL, &it, NULL);

    int status = kissat_solve(solver);

    setitimer(ITIMER_REAL, &zit, NULL);
    g_active_kissat = NULL;
    sigaction(SIGALRM, &old_sa, NULL);

    res.elapsed_sec = sat_now_sec() - t0;

    if (status == 10) {
        for (int v = 0; v < cnf->n; ++v) {
            int val = kissat_value(solver, v + 1);
            out_assign[v] = (val >= 0) ? 1 : -1;
        }
        res.verified_unsat = cnf_count_unsat(cnf, out_assign);
        if (res.verified_unsat == 0) {
            res.solved = 1;
            res.best_unsat = 0;
        } else {
            res.best_unsat = res.verified_unsat;
        }
    } else if (status == 20) {
        res.unsat_proven = 1;
    }

    kissat_release(solver);
    return res;
}

int main(int argc, char **argv) {
    const char *corpus_dir = "corpus_n9a";
    const char *out_json = "logs/kissat_n9a.json";
    const char *wit_jsonl = "logs/kissat_n9a_witnesses.jsonl";
    const char *only_family = NULL;
    double timeout_sec = 2.0;
    double fact36_tmo = 5.0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--witnesses") == 0 && i + 1 < argc) wit_jsonl = argv[++i];
        else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) timeout_sec = atof(argv[++i]);
        else if (strcmp(argv[i], "--fact36-timeout") == 0 && i + 1 < argc) fact36_tmo = atof(argv[++i]);
        else if (strcmp(argv[i], "--family") == 0 && i + 1 < argc) only_family = argv[++i];
    }

    printf("[KISSAT] Linked signature: %s (version %s)\n", kissat_signature(), kissat_version());
    HarnessSolver solvers[] = { {"KISSAT_4_0_4", solve_kissat_default} };
    return harness_run_suite(corpus_dir, out_json, wit_jsonl, timeout_sec, fact36_tmo,
                             solvers, 1, "KISSAT_4_0_4", only_family);
}
