/*
 * kissat_runner.c
 *
 * Stage N8-A External SOTA Control: Real Kissat 4.0.4 (linked via libkissat.a)
 * wrapped cleanly inside the shared zero-cheat bench_harness.h.
 *
 * Advantages of direct IPASIR/libkissat.a linking:
 *   - Exact apples-to-apples in-memory CNF timing (zero fork/exec/file-parse overhead).
 *   - Sub-millisecond wall-clock timeout enforcement via POSIX setitimer(ITIMER_REAL)
 *     calling kissat_terminate() (matching Kissat's official alarm mechanism, upgraded
 *     from integer seconds to fractional sub-second precision for 0.50s / 2.00s).
 *   - Full witness extraction and independent JSONL verification via verify_and_analyze_n7.py.
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wextra -Werror \
 *       -I/tmp/opencode/kissat-build/src kissat_runner.c \
 *       /tmp/opencode/kissat-build/build/libkissat.a -lm -o kissat_runner
 */

#define _POSIX_C_SOURCE 200809L

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../n7_pnp_toroidal_3sat_hillclimb/bench_harness.h"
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
    if (s != NULL) {
        kissat_terminate(s);
    }
}

static SolveResult solve_kissat_core(const CNF *cnf, int8_t *out_assign,
                                     double timeout_sec, uint64_t seed,
                                     const char *cfg_name) {
    (void)seed; /* Keep Kissat's official default seed (0) for exact CLI parity */
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    double t0 = sat_now_sec();

    kissat *solver = kissat_init();
    kissat_set_option(solver, "quiet", 1);
    if (cfg_name != NULL) {
        kissat_set_configuration(solver, cfg_name);
    }
    kissat_reserve(solver, cnf->n);

    for (int c = 0; c < cnf->m; ++c) {
        const Clause *cl = &cnf->cl[c];
        for (int j = 0; j < cl->len; ++j) {
            int lit = cl->sign[j] * (cl->var[j] + 1);
            kissat_add(solver, lit);
        }
        kissat_add(solver, 0);
    }

    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = kissat_sigalrm_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    sigaction(SIGALRM, &sa, &old_sa);

    g_kissat_timed_out = 0;
    g_active_kissat = solver;

    struct itimerval it, zero_it;
    memset(&it, 0, sizeof(it));
    memset(&zero_it, 0, sizeof(zero_it));
    double rem = timeout_sec - (sat_now_sec() - t0);
    if (rem < 1e-4) rem = 1e-4;
    it.it_value.tv_sec = (time_t)rem;
    it.it_value.tv_usec = (suseconds_t)((rem - (double)it.it_value.tv_sec) * 1e6);
    if (it.it_value.tv_sec == 0 && it.it_value.tv_usec < 100) it.it_value.tv_usec = 100;
    setitimer(ITIMER_REAL, &it, NULL);

    int status = kissat_solve(solver);

    /* Cancel timer and disarm handler BEFORE releasing solver */
    setitimer(ITIMER_REAL, &zero_it, NULL);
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

static SolveResult solve_kissat_default(const CNF *cnf, int8_t *out_assign,
                                        double timeout_sec, uint64_t seed) {
    return solve_kissat_core(cnf, out_assign, timeout_sec, seed, NULL);
}

static SolveResult solve_kissat_satcfg(const CNF *cnf, int8_t *out_assign,
                                       double timeout_sec, uint64_t seed) {
    return solve_kissat_core(cnf, out_assign, timeout_sec, seed, "sat");
}

int main(int argc, char **argv) {
    const char *corpus_dir = "../n7_pnp_toroidal_3sat_hillclimb/corpus";
    const char *out_json = "logs/kissat_std.json";
    const char *wit_jsonl = "logs/kissat_std_witnesses.jsonl";
    const char *only_solver = "KISSAT_4_0_4";
    const char *only_family = NULL;
    double timeout_sec = 0.5;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--witnesses") == 0 && i + 1 < argc) wit_jsonl = argv[++i];
        else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) timeout_sec = atof(argv[++i]);
        else if (strcmp(argv[i], "--solver") == 0 && i + 1 < argc) only_solver = argv[++i];
        else if (strcmp(argv[i], "--all-solvers") == 0) only_solver = NULL;
        else if (strcmp(argv[i], "--family") == 0 && i + 1 < argc) only_family = argv[++i];
    }

    printf("[KISSAT] Linked signature: %s (version %s)\n", kissat_signature(), kissat_version());

    HarnessSolver solvers[] = {
        {"KISSAT_4_0_4",     solve_kissat_default},
        {"KISSAT_4_0_4_SAT", solve_kissat_satcfg}
    };
    return harness_run_suite(corpus_dir, out_json, wit_jsonl, timeout_sec,
                             solvers, 2, only_solver, only_family);
}
