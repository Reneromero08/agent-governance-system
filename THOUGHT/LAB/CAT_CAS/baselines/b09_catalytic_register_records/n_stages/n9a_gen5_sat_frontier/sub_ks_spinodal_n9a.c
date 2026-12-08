/*
 * sub_ks_spinodal_n9a.c
 *
 * Stage N9-A Honest Sub-KS Spinodal Phase-Boundary Map:
 *   GEN5_PURE_NO_CDCL (Kikuchi 4-var super-factors + Floquet breathing + Low-Amp
 *                      + 4+4 Coupled-Replica Local-Entropy + SR kicks; ZERO CDCL, ZERO GF(2))
 *   vs
 *   GEN4_AR_ZB_BP     (N8-A Bethe 3-clause AR-ZB-BP baseline, broad lam3=0.40..0.85)
 *   vs
 *   KISSAT_4_0_4      (Real external Kissat 4.0.4 via libkissat.a, standalone comparison only)
 *
 * Grid:
 *   p0 in {0.140, 0.155, 0.170, 0.185, 0.200, 0.250}
 *   n  in {800, 1500, 3000}, alpha = 4.26, 5 fresh disjoint instances per cell
 *   Identical wall-clock timeout = 1.50s across ALL 3 solvers!
 *
 * Emits:
 *   - Clean stdout comparison table (tot/5, pl/5, med_ms)
 *   - logs/spinodal_grid.json (machine-readable per-cell summary)
 *   - logs/spinodal_grid_witnesses.jsonl (full witnesses for independent Python verification)
 */

#define _POSIX_C_SOURCE 200809L
#define GEN5_NO_MAIN
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "gen5_solver.c"
#pragma GCC diagnostic pop

#include "/tmp/opencode/kissat-build/src/kissat.h"
#include <signal.h>
#include <sys/time.h>

static kissat *volatile g_spin_kissat = NULL;
static void spin_kissat_alrm(int sig) {
    (void)sig;
    kissat *s = g_spin_kissat;
    if (s != NULL) kissat_terminate(s);
}

static int run_kissat_spin(const CNF *cnf, int8_t *out, double timeout_sec, double *elapsed_out) {
    double t0 = sat_now_sec();
    kissat *slv = kissat_init();
    kissat_set_option(slv, "quiet", 1);
    kissat_reserve(slv, cnf->n);
    for (int c = 0; c < cnf->m; ++c) {
        int a = cnf->cl_off[c], b = cnf->cl_off[c + 1];
        for (int k = a; k < b; ++k) kissat_add(slv, lit_to_dimacs(cnf->cl_lits[k]));
        kissat_add(slv, 0);
    }
    struct sigaction sa, old_sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = spin_kissat_alrm;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGALRM, &sa, &old_sa);
    g_spin_kissat = slv;

    struct itimerval it, zit;
    memset(&it, 0, sizeof(it));
    memset(&zit, 0, sizeof(zit));
    double rem = timeout_sec - (sat_now_sec() - t0);
    if (rem < 1e-4) rem = 1e-4;
    it.it_value.tv_sec = (time_t)rem;
    it.it_value.tv_usec = (suseconds_t)((rem - (double)it.it_value.tv_sec) * 1e6);
    if (it.it_value.tv_sec == 0 && it.it_value.tv_usec < 100) it.it_value.tv_usec = 100;
    setitimer(ITIMER_REAL, &it, NULL);

    int r = kissat_solve(slv);

    setitimer(ITIMER_REAL, &zit, NULL);
    g_spin_kissat = NULL;
    sigaction(SIGALRM, &old_sa, NULL);

    int solved = 0;
    if (r == 10) {
        for (int v = 0; v < cnf->n; ++v) out[v] = (kissat_value(slv, v + 1) >= 0) ? 1 : -1;
        if (cnf_count_unsat(cnf, out) == 0) solved = 1;
    }
    kissat_release(slv);
    *elapsed_out = sat_now_sec() - t0;
    return solved;
}

/* Faithful N8-A Bethe 3-clause AR-ZB-BP baseline (sub_ks_phase_boundary.c bank lam3=0.40..0.85
 * + identical ProbSAT polish trigger when u <= 40 for apples-to-apples ablation vs GEN5 Kikuchi!) */
static int run_gen4_ar_zb_baseline(const CNF *cnf, int8_t *out, double timeout_sec,
                                   uint64_t *rng, double *elapsed_out) {
    double t0 = sat_now_sec(), deadline = t0 + timeout_sec;
    int n = cnf->n, m = cnf->m;
    G5ZbCl3 *cl3 = (G5ZbCl3*)malloc((size_t)m * sizeof(G5ZbCl3));
    int m3 = 0;
    for (int c = 0; c < m; ++c) {
        int a = cnf->cl_off[c];
        if (cnf->cl_off[c + 1] - a == 3) {
            cl3[m3].v0 = lit_var(cnf->cl_lits[a]);
            cl3[m3].v1 = lit_var(cnf->cl_lits[a + 1]);
            cl3[m3].v2 = lit_var(cnf->cl_lits[a + 2]);
            cl3[m3].s0 = (float)lit_sign(cnf->cl_lits[a]);
            cl3[m3].s1 = (float)lit_sign(cnf->cl_lits[a + 1]);
            cl3[m3].s2 = (float)lit_sign(cnf->cl_lits[a + 2]);
            m3++;
        }
    }
    __m256 *u0 = g5_alloc_m256((size_t)m3);
    __m256 *u1 = g5_alloc_m256((size_t)m3);
    __m256 *u2 = g5_alloc_m256((size_t)m3);
    __m256 *Hb = g5_alloc_m256((size_t)n);
    int *perm = (int*)malloc((size_t)m3 * sizeof(int));
    int8_t *cand = (int8_t*)malloc((size_t)n);
    for (int c = 0; c < m3; ++c) perm[c] = c;

    static const float lam3_b[3][8] = {
        {0.42f, 0.48f, 0.52f, 0.56f, 0.60f, 0.66f, 0.72f, 0.80f},
        {0.45f, 0.50f, 0.56f, 0.60f, 0.64f, 0.70f, 0.76f, 0.85f},
        {0.40f, 0.46f, 0.54f, 0.58f, 0.62f, 0.68f, 0.74f, 0.82f}
    };
    static const float fl_b[3][8] = {
        {0.42f, 0.36f, 0.32f, 0.28f, 0.25f, 0.22f, 0.20f, 0.18f},
        {0.35f, 0.40f, 0.32f, 0.28f, 0.25f, 0.22f, 0.20f, 0.18f},
        {0.45f, 0.38f, 0.30f, 0.26f, 0.24f, 0.20f, 0.18f, 0.15f}
    };
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.0f);
    const __m256 sign_bit = _mm256_set1_ps(-0.0f);
    const __m256 v_damp = _mm256_set1_ps(0.55f), v_omd = _mm256_set1_ps(0.45f);
    const float inv_n = 1.0f / (float)n;

    int solved = 0, rnd = 0, best_u = m;
    uint64_t steps = 0;
    float init_h[8] __attribute__((aligned(32)));
    float lam2_a[8] __attribute__((aligned(32)));
    float nlam2_a[8] __attribute__((aligned(32)));
    float ma[8] __attribute__((aligned(32)));
    float sc_a[8] __attribute__((aligned(32)));

    while (!solved && sat_now_sec() < deadline) {
        int bi = rnd % 3;
        const float *l3 = lam3_b[bi], *fl = fl_b[bi];
        for (int L = 0; L < 8; ++L) { lam2_a[L] = (1.0f - l3[L]) / 3.0f; nlam2_a[L] = -lam2_a[L]; }
        __m256 v_lam3 = _mm256_loadu_ps(l3);
        __m256 v_lam2 = _mm256_load_ps(lam2_a);
        __m256 v_nlam2 = _mm256_load_ps(nlam2_a);

        for (int i = m3 - 1; i > 0; --i) {
            int j = (int)(sat_rng_next(rng) % (uint64_t)(i + 1));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        for (int c = 0; c < m3; ++c) { u0[c] = zero; u1[c] = zero; u2[c] = zero; }
        for (int v = 0; v < n; ++v) {
            uint64_t rb = sat_rng_next(rng);
            for (int L = 0; L < 8; ++L) init_h[L] = ((rb >> L) & 1ULL) ? 1.5f : -1.5f;
            Hb[v] = _mm256_load_ps(init_h);
        }

        int last_pol = -100;
        for (int it = 0; it < 140 && !solved && sat_now_sec() < deadline; ++it) {
            int rev = (it & 1);
            for (int sc = 0; sc < m3; ++sc) {
                int c = perm[rev ? (m3 - 1 - sc) : sc];
                int v0 = cl3[c].v0, v1 = cl3[c].v1, v2 = cl3[c].v2;
                __m256 s0 = _mm256_set1_ps(cl3[c].s0), s1 = _mm256_set1_ps(cl3[c].s1), s2 = _mm256_set1_ps(cl3[c].s2);
                __m256 ou0 = u0[c], ou1 = u1[c], ou2 = u2[c];
                __m256 m0 = g5_tanh(_mm256_fmsub_ps(s0, Hb[v0], ou0));
                __m256 m1 = g5_tanh(_mm256_fmsub_ps(s1, Hb[v1], ou1));
                __m256 m2 = g5_tanh(_mm256_fmsub_ps(s2, Hb[v2], ou2));
                __m256 m12 = _mm256_mul_ps(m1, m2), m02 = _mm256_mul_ps(m0, m2), m01 = _mm256_mul_ps(m0, m1);
                __m256 nm0 = _mm256_mul_ps(_mm256_fmadd_ps(v_nlam2, _mm256_add_ps(m1, m2), _mm256_mul_ps(v_lam3, m12)),
                                           g5_rcp(_mm256_fnmadd_ps(v_lam2, m12, one)));
                __m256 nm1 = _mm256_mul_ps(_mm256_fmadd_ps(v_nlam2, _mm256_add_ps(m0, m2), _mm256_mul_ps(v_lam3, m02)),
                                           g5_rcp(_mm256_fnmadd_ps(v_lam2, m02, one)));
                __m256 nm2 = _mm256_mul_ps(_mm256_fmadd_ps(v_nlam2, _mm256_add_ps(m0, m1), _mm256_mul_ps(v_lam3, m01)),
                                           g5_rcp(_mm256_fnmadd_ps(v_lam2, m01, one)));
                __m256 uu0 = _mm256_fmadd_ps(v_damp, g5_atanh(nm0), _mm256_mul_ps(v_omd, ou0));
                __m256 uu1 = _mm256_fmadd_ps(v_damp, g5_atanh(nm1), _mm256_mul_ps(v_omd, ou1));
                __m256 uu2 = _mm256_fmadd_ps(v_damp, g5_atanh(nm2), _mm256_mul_ps(v_omd, ou2));
                u0[c] = uu0; u1[c] = uu1; u2[c] = uu2;
                Hb[v0] = _mm256_fmadd_ps(s0, _mm256_sub_ps(uu0, ou0), Hb[v0]);
                Hb[v1] = _mm256_fmadd_ps(s1, _mm256_sub_ps(uu1, ou1), Hb[v1]);
                Hb[v2] = _mm256_fmadd_ps(s2, _mm256_sub_ps(uu2, ou2), Hb[v2]);
            }
            for (int v = 0; v < n; ++v) Hb[v] = zero;
            for (int c = 0; c < m3; ++c) {
                Hb[cl3[c].v0] = _mm256_fmadd_ps(_mm256_set1_ps(cl3[c].s0), u0[c], Hb[cl3[c].v0]);
                Hb[cl3[c].v1] = _mm256_fmadd_ps(_mm256_set1_ps(cl3[c].s1), u1[c], Hb[cl3[c].v1]);
                Hb[cl3[c].v2] = _mm256_fmadd_ps(_mm256_set1_ps(cl3[c].s2), u2[c], Hb[cl3[c].v2]);
            }
            __m256 vs = zero;
            for (int v = 0; v < n; ++v) vs = _mm256_add_ps(vs, _mm256_andnot_ps(sign_bit, Hb[v]));
            _mm256_store_ps(ma, vs);
            int ns = 0, cm = 0;
            for (int L = 0; L < 8; ++L) {
                ma[L] *= inv_n;
                if (ma[L] > 1e-5f && ma[L] < fl[L]) {
                    float sc = fl[L] / ma[L]; if (sc > 2.5f) sc = 2.5f;
                    sc_a[L] = sc; ma[L] *= sc; ns = 1;
                } else sc_a[L] = 1.0f;
                if (ma[L] > 1.25f) cm |= (1 << L);
            }
            if (ns) {
                __m256 vsc = _mm256_load_ps(sc_a);
                for (int c = 0; c < m3; ++c) { u0[c] = _mm256_mul_ps(u0[c], vsc); u1[c] = _mm256_mul_ps(u1[c], vsc); u2[c] = _mm256_mul_ps(u2[c], vsc); }
                for (int v = 0; v < n; ++v) Hb[v] = _mm256_mul_ps(Hb[v], vsc);
            }
            if (cm) {
                for (int L = 0; L < 8; ++L) {
                    if (!(cm & (1 << L))) continue;
                    int bit = 1 << L;
                    for (int v = 0; v < n; ++v) cand[v] = (_mm256_movemask_ps(Hb[v]) & bit) ? -1 : 1;
                    int u = cnf_count_unsat(cnf, cand);
                    if (u == 0) { memcpy(out, cand, (size_t)n); solved = 1; break; }
                    if (u <= 40 && ma[L] > 1.35f && (it - last_pol >= 25) && sat_now_sec() < deadline) {
                        last_pol = it;
                        double pdl = sat_now_sec() + 0.008;
                        if (pdl > deadline) pdl = deadline;
                        if (g5_cool_probsat(cnf, out, cand, 2.30, pdl, rng, &best_u, &steps, NULL)) {
                            solved = 1; break;
                        }
                    }
                }
            }
        }
        rnd++;
    }
    *elapsed_out = sat_now_sec() - t0;
    free(cl3); free(u0); free(u1); free(u2); free(Hb); free(perm); free(cand);
    return solved;
}

static void write_spin_witness(FILE *fw, const char *solver, int n, int m, double p0,
                               uint64_t seed, double q_abs, double elapsed_ms, const int8_t *sol) {
    if (!fw) return;
    fprintf(fw, "{\"solver\":\"%s\",\"n\":%d,\"m\":%d,\"p0\":%.3f,\"seed\":%llu,\"q_abs\":%.6f,\"ms\":%.3f,\"assign\":\"",
            solver, n, m, p0, (unsigned long long)seed, q_abs, elapsed_ms);
    for (int v = 0; v < n; ++v) fputc(sol[v] > 0 ? '1' : '0', fw);
    fprintf(fw, "\"}\n");
}

int main(int argc, char **argv) {
    double tmo = 1.50;
    const char *out_json = "logs/spinodal_grid.json";
    const char *wit_jsonl = "logs/spinodal_grid_witnesses.jsonl";
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) tmo = atof(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--witnesses") == 0 && i + 1 < argc) wit_jsonl = argv[++i];
    }

    static const double p0s[6] = {0.140, 0.155, 0.170, 0.185, 0.200, 0.250};
    static const int ns[3] = {800, 1500, 3000};
    const int N_INST = 5;
    uint64_t rng_g4 = 0x9D400001ULL;

    FILE *fj = fopen(out_json, "w");
    FILE *fw = fopen(wit_jsonl, "w");
    if (!fj || !fw) { fprintf(stderr, "Cannot open output files!\n"); return 1; }
    fprintf(fj, "{\n  \"alpha\": 4.26,\n  \"instances_per_cell\": %d,\n  \"timeout_sec\": %.2f,\n  \"cells\": [\n", N_INST, tmo);

    printf("=== STAGE N9-A SUB-KS SPINODAL PHASE-BOUNDARY MAP (alpha=4.26, %d fresh disjoint inst/cell, tmo=%.2fs) ===\n", N_INST, tmo);
    printf("%-6s %-6s %-5s | %-23s | %-23s | %-23s\n",
           "p0", "lam_pl", "n", "GEN4_AR_ZB_BP", "GEN5_PURE_NO_CDCL", "KISSAT_4_0_4");
    printf("-----------------------------------------------------------------------------------------------------\n");

    int first_cell = 1;
    for (int pi = 0; pi < 6; ++pi) {
        double p0 = p0s[pi];
        double lam_pl = 2.0 * 4.26 * (1.0 - 4.0 * p0);
        for (int ni = 0; ni < 3; ++ni) {
            int n = ns[ni], m = (int)llround(4.26 * (double)n);
            int tot[3] = {0, 0, 0}, plh[3] = {0, 0, 0};
            double ts_all[3][5], ts_pl[3][5];
            int8_t *sol = (int8_t*)malloc((size_t)n);
            int8_t *pl  = (int8_t*)malloc((size_t)n);

            for (int i = 0; i < N_INST; ++i) {
                uint64_t seed = 0x9D00000000ULL + (uint64_t)(pi + 1) * 100000ULL + (uint64_t)n * 10ULL + (uint64_t)i;
                CNF cnf; gen_barthel_3sat(&cnf, n, m, p0, seed);
                uint64_t vr = seed;
                for (int v = 0; v < n; ++v) pl[v] = (sat_rng_next(&vr) & 1ULL) ? 1 : -1;

                /* 0: GEN4_AR_ZB_BP */
                double el = 0.0;
                memset(sol, 0, (size_t)n);
                if (run_gen4_ar_zb_baseline(&cnf, sol, tmo, &rng_g4, &el)) {
                    if (cnf_count_unsat(&cnf, sol) != 0) { fprintf(stderr, "FATAL VERIFY FAIL G4!\n"); exit(2); }
                    double q = 0.0; for (int v = 0; v < n; ++v) q += (double)sol[v] * (double)pl[v];
                    double qa = fabs(q) / (double)n;
                    ts_all[0][tot[0]++] = el * 1e3;
                    if (qa > 0.5) ts_pl[0][plh[0]++] = el * 1e3;
                    write_spin_witness(fw, "GEN4_AR_ZB_BP", n, m, p0, seed, qa, el * 1e3, sol);
                }

                /* 1: GEN5_PURE_NO_CDCL (literal exact solver!) */
                memset(sol, 0, (size_t)n);
                SolveResult r5 = solve_gen5_pure_no_cdcl(&cnf, sol, tmo, 0x9D500000ULL + seed);
                if (r5.solved) {
                    if (cnf_count_unsat(&cnf, sol) != 0) { fprintf(stderr, "FATAL VERIFY FAIL G5!\n"); exit(2); }
                    double q = 0.0; for (int v = 0; v < n; ++v) q += (double)sol[v] * (double)pl[v];
                    double qa = fabs(q) / (double)n;
                    ts_all[1][tot[1]++] = r5.elapsed_sec * 1e3;
                    if (qa > 0.5) ts_pl[1][plh[1]++] = r5.elapsed_sec * 1e3;
                    write_spin_witness(fw, "GEN5_PURE_NO_CDCL", n, m, p0, seed, qa, r5.elapsed_sec * 1e3, sol);
                }

                /* 2: KISSAT_4_0_4 */
                el = 0.0;
                memset(sol, 0, (size_t)n);
                if (run_kissat_spin(&cnf, sol, tmo, &el)) {
                    if (cnf_count_unsat(&cnf, sol) != 0) { fprintf(stderr, "FATAL VERIFY FAIL KISSAT!\n"); exit(2); }
                    double q = 0.0; for (int v = 0; v < n; ++v) q += (double)sol[v] * (double)pl[v];
                    double qa = fabs(q) / (double)n;
                    ts_all[2][tot[2]++] = el * 1e3;
                    if (qa > 0.5) ts_pl[2][plh[2]++] = el * 1e3;
                    write_spin_witness(fw, "KISSAT_4_0_4", n, m, p0, seed, qa, el * 1e3, sol);
                }

                cnf_free(&cnf);
            }

            double med_all[3] = {-1.0, -1.0, -1.0}, med_pl[3] = {-1.0, -1.0, -1.0};
            for (int s = 0; s < 3; ++s) {
                if (tot[s] > 0) { qsort(ts_all[s], (size_t)tot[s], sizeof(double), harness_cmp_dbl); med_all[s] = ts_all[s][tot[s] / 2]; }
                if (plh[s] > 0) { qsort(ts_pl[s], (size_t)plh[s], sizeof(double), harness_cmp_dbl); med_pl[s] = ts_pl[s][plh[s] / 2]; }
            }

            printf("%5.3f  %6.3f %5d |", p0, lam_pl, n);
            for (int s = 0; s < 3; ++s) {
                if (tot[s] > 0) printf(" %d/5 (%dp) %7.1fms    |", tot[s], plh[s], med_all[s]);
                else            printf(" 0/5 (0p)       ---    |");
            }
            printf("\n");
            fflush(stdout);

            if (!first_cell) fprintf(fj, ",\n");
            first_cell = 0;
            fprintf(fj, "    {\"p0\":%.3f,\"lam_pl\":%.4f,\"n\":%d,\"m\":%d,"
                        "\"GEN4_AR_ZB_BP\":{\"solved\":%d,\"planted\":%d,\"med_ms\":%.2f,\"med_pl_ms\":%.2f},"
                        "\"GEN5_PURE_NO_CDCL\":{\"solved\":%d,\"planted\":%d,\"med_ms\":%.2f,\"med_pl_ms\":%.2f},"
                        "\"KISSAT_4_0_4\":{\"solved\":%d,\"planted\":%d,\"med_ms\":%.2f,\"med_pl_ms\":%.2f}}",
                    p0, lam_pl, n, m,
                    tot[0], plh[0], med_all[0], med_pl[0],
                    tot[1], plh[1], med_all[1], med_pl[1],
                    tot[2], plh[2], med_all[2], med_pl[2]);

            free(sol); free(pl);
        }
    }

    fprintf(fj, "\n  ]\n}\n");
    fclose(fj); fclose(fw);
    printf("Saved %s and %s\n", out_json, wit_jsonl);
    return 0;
}
