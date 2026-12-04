/*
 * build_corpus_n8a.c
 *
 * Stage N8-A Below-Kesten-Stigum & Hard Unplanted Moonshot Gauntlet Generator
 * + Built-in PROBSAT / WALKSAT_SKC benchmark runner on any manifest corpus.
 *
 * Generates frozen corpus_n8a/ (130 instances = 120 SAT + 10 UNSAT, completely
 * disjoint seeds from N7, zero witness leakage):
 *   1. barthel_p105, barthel_p115, barthel_p125, barthel_p140:
 *        Quiet-planted glassy 3-SAT at alpha = 4.26, n in {800, 1500}, 10 each (80 total)
 *        AT & BELOW Kesten-Stigum threshold p0_KS = 0.10165 (lam_KS = sqrt(6*alpha) = 5.0557).
 *        Verifies statistically: literal bias ~ 0.000, mu2 ~ -(1-4*p0)/3, mu3 ~ +4*p0.
 *   2. unplanted_hard:
 *        Uniform random critical 3-SAT at alpha = 4.26, n in {400, 600, 800, 1000},
 *        10 SAT instances each (40 total), certified by PROBSAT (2.0s) / rSP fallback (2.0s),
 *        with witness immediately wiped before saving DIMACS.
 *   3. unsat_n8a:
 *        10 Kissat 4.0.4 certified UNSAT controls at n = 120, alpha = 4.50 (m = 540).
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wextra -Werror \
 *       -I/tmp/opencode/kissat-build/src build_corpus_n8a.c \
 *       /tmp/opencode/kissat-build/build/libkissat.a -lm -o build_corpus_n8a
 */

#define _POSIX_C_SOURCE 200809L

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../n7_pnp_toroidal_3sat_hillclimb/baselines_sota.h"
#include "../n7_pnp_toroidal_3sat_hillclimb/bench_harness.h"
#pragma GCC diagnostic pop

#include "kissat.h"
#include <signal.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>

static void ensure_dir(const char *path) {
    mkdir(path, 0755);
}

static kissat *volatile g_cert_kissat = NULL;
static void cert_alarm_handler(int sig) {
    (void)sig;
    kissat *s = g_cert_kissat;
    if (s != NULL) kissat_terminate(s);
}

/* Returns 10=SAT, 20=UNSAT, 0=TIMEOUT */
static int kissat_check_cnf(const CNF *cnf, double timeout_sec) {
    kissat *s = kissat_init();
    kissat_set_option(s, "quiet", 1);
    kissat_reserve(s, cnf->n);
    for (int c = 0; c < cnf->m; ++c) {
        for (int j = 0; j < cnf->cl[c].len; ++j)
            kissat_add(s, cnf->cl[c].sign[j] * (cnf->cl[c].var[j] + 1));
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

/* Compact 1-RSB rSP + ProbSAT polish certifier for unplanted_hard SAT generation */
static int certify_rsp_sat(const CNF *cnf, int8_t *out_assign, double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    double deadline = t0 + timeout_sec;
    int n = cnf->n, m = cnf->m;
    int E = 0;
    int *cl_off = (int*)malloc((size_t)(m + 1) * sizeof(int));
    for (int c = 0; c < m; ++c) { cl_off[c] = E; E += cnf->cl[c].len; }
    cl_off[m] = E;
    int *e_var = (int*)malloc((size_t)(E > 0 ? E : 1) * sizeof(int));
    int8_t *e_sgn = (int8_t*)malloc((size_t)(E > 0 ? E : 1));
    int idx = 0;
    for (int c = 0; c < m; ++c) {
        for (int j = 0; j < cnf->cl[c].len; ++j) {
            e_var[idx] = cnf->cl[c].var[j];
            e_sgn[idx] = (int8_t)cnf->cl[c].sign[j];
            idx++;
        }
    }

    const double Z_EPS = 1e-12;
    double *eta = (double*)malloc((size_t)(E > 0 ? E : 1) * sizeof(double));
    double *pp = (double*)malloc((size_t)n * sizeof(double));
    double *pm = (double*)malloc((size_t)n * sizeof(double));
    int *zp = (int*)malloc((size_t)n * sizeof(int));
    int *zm = (int*)malloc((size_t)n * sizeof(int));
    double *mu = (double*)malloc((size_t)n * sizeof(double));
    double *ext_p = (double*)malloc((size_t)n * sizeof(double));
    double *ext_m = (double*)malloc((size_t)n * sizeof(double));
    int *perm = (int*)malloc((size_t)m * sizeof(int));
    int8_t *cand = (int8_t*)malloc((size_t)n);
    int8_t *best_cand = (int8_t*)malloc((size_t)n);
    for (int c = 0; c < m; ++c) perm[c] = c;

    uint64_t rng = seed ? seed : 0x59C3A7ULL;
    int solved = 0;
    static const double lr_s[4]   = {0.03, 0.015, 0.05, 0.02};
    static const double cap_s[4]  = {0.80, 0.90,  0.70, 0.85};
    static const double damp_s[4] = {0.75, 0.65,  0.80, 0.70};

    for (int trial = 0; trial < 8 && !solved && sat_now_sec() < deadline; ++trial) {
        double lr = lr_s[trial & 3], mu_cap = cap_s[trial & 3], damp = damp_s[trial & 3];
        for (int i = m - 1; i > 0; --i) {
            int j = (int)(sat_rng_next(&rng) % (uint64_t)(i + 1));
            int t = perm[i]; perm[i] = perm[j]; perm[j] = t;
        }
        for (int i = 0; i < n; ++i) {
            pp[i] = 1.0; pm[i] = 1.0; zp[i] = 0; zm[i] = 0;
            mu[i] = 0.0; ext_p[i] = 1.0; ext_m[i] = 1.0;
        }
        for (int e = 0; e < E; ++e) {
            double ev = 0.05 + 0.45 * sat_rng_u01(&rng);
            eta[e] = ev;
            int v = e_var[e];
            if (e_sgn[e] > 0) pp[v] *= (1.0 - ev); else pm[v] *= (1.0 - ev);
        }

        int best_u = m + 1;
        int warmup = 20, max_sw = 240;
        for (int t = 1; t <= max_sw && sat_now_sec() < deadline; ++t) {
            int rev = (t & 1);
            double max_eta = 0.0;
            for (int sc = 0; sc < m; ++sc) {
                int c = perm[rev ? (m - 1 - sc) : sc];
                int a = cl_off[c], k = cl_off[c + 1] - a;
                double pu[3];
                for (int j = 0; j < k; ++j) {
                    int v = e_var[a + j];
                    double oom = 1.0 - eta[a + j];
                    double Ps, Po;
                    if (e_sgn[a + j] > 0) {
                        Ps = (oom <= Z_EPS) ? ((zp[v] > 1) ? 0.0 : pp[v] * ext_p[v]) : ((zp[v] > 0) ? 0.0 : (pp[v] / oom) * ext_p[v]);
                        Po = (zm[v] > 0) ? 0.0 : pm[v] * ext_m[v];
                    } else {
                        Ps = (oom <= Z_EPS) ? ((zm[v] > 1) ? 0.0 : pm[v] * ext_m[v]) : ((zm[v] > 0) ? 0.0 : (pm[v] / oom) * ext_m[v]);
                        Po = (zp[v] > 0) ? 0.0 : pp[v] * ext_p[v];
                    }
                    if (Ps > 1.0) Ps = 1.0;
                    if (Po > 1.0) Po = 1.0;
                    double piu = (1.0 - Po) * Ps, pis = (1.0 - Ps) * Po, pi0 = Ps * Po;
                    double den = piu + pis + pi0;
                    pu[j] = (den > 1e-18) ? (piu / den) : 0.5;
                }
                for (int j = 0; j < k; ++j) {
                    double ne = 1.0;
                    for (int r = 0; r < k; ++r) if (r != j) ne *= pu[r];
                    if (ne > 1.0 - 1e-11) ne = 1.0 - 1e-11;
                    double oe = eta[a + j];
                    double new_e = (1.0 - damp) * oe + damp * ne;
                    if (new_e > max_eta) max_eta = new_e;
                    eta[a + j] = new_e;
                    int v = e_var[a + j];
                    double oom = 1.0 - oe, nom = 1.0 - new_e;
                    if (e_sgn[a + j] > 0) {
                        if (oom <= Z_EPS) zp[v]--; else pp[v] /= oom;
                        if (nom <= Z_EPS) zp[v]++; else pp[v] *= nom;
                    } else {
                        if (oom <= Z_EPS) zm[v]--; else pm[v] /= oom;
                        if (nom <= Z_EPS) zm[v]++; else pm[v] *= nom;
                    }
                }
            }
            if ((t & 15) == 0) {
                for (int i = 0; i < n; ++i) { pp[i] = 1.0; pm[i] = 1.0; zp[i] = 0; zm[i] = 0; }
                for (int e = 0; e < E; ++e) {
                    int v = e_var[e]; double om = 1.0 - eta[e];
                    if (e_sgn[e] > 0) { if (om <= Z_EPS) zp[v]++; else pp[v] *= om; }
                    else              { if (om <= Z_EPS) zm[v]++; else pm[v] *= om; }
                }
            }
            if (t == warmup && max_eta < 1e-3) break;
            double eff_cap = (t > warmup) ? mu_cap * (1.0 - exp(-0.02 * (double)(t - warmup))) : 0.0;
            for (int i = 0; i < n; ++i) {
                double Pp_cl = (zp[i] > 0) ? 0.0 : pp[i];
                double Pm_cl = (zm[i] > 0) ? 0.0 : pm[i];
                double pip = (1.0 - Pp_cl) * Pm_cl, pim = (1.0 - Pm_cl) * Pp_cl, pi0 = Pp_cl * Pm_cl;
                double den = pip + pim + pi0;
                double b_cl = (den > 1e-18) ? ((pip - pim) / den) : 0.0;
                if (t > warmup) {
                    double drive = b_cl;
                    if (fabs(drive) < 1e-3 && fabs(mu[i]) < 0.05)
                        drive = 0.05 * (2.0 * sat_rng_u01(&rng) - 1.0);
                    double nmu = 0.97 * mu[i] + lr * drive;
                    if (nmu > eff_cap) nmu = eff_cap; else if (nmu < -eff_cap) nmu = -eff_cap;
                    mu[i] = nmu;
                    if (nmu >= 0.0) { ext_p[i] = 1.0 - nmu; ext_m[i] = 1.0; }
                    else            { ext_p[i] = 1.0; ext_m[i] = 1.0 + nmu; }
                }
                double Pp = Pp_cl * ext_p[i], Pm = Pm_cl * ext_m[i];
                double b_tot = (1.0 - Pp) * Pm - (1.0 - Pm) * Pp;
                cand[i] = (b_tot >= 0.0) ? 1 : -1;
            }
            int u = cnf_count_unsat(cnf, cand);
            if (u < best_u) { best_u = u; memcpy(best_cand, cand, (size_t)n); }
            if (u == 0) { memcpy(out_assign, cand, (size_t)n); solved = 1; break; }
        }
        /* Warm ProbSAT polish from best_cand if close */
        if (!solved && best_u <= n / 8 + 20 && sat_now_sec() < deadline) {
            SlsState st;
            sls_init(&st, cnf, &rng);
            /* Re-initialize state from best_cand */
            st.n_unsat = 0;
            memset(st.brk_cnt, 0, (size_t)n * sizeof(int));
            memcpy(st.val, best_cand, (size_t)n);
            for (int c = 0; c < m; ++c) {
                int sc = 0, sx = 0;
                for (int j = 0; j < cnf->cl[c].len; ++j) {
                    int v = cnf->cl[c].var[j];
                    if (st.val[v] == cnf->cl[c].sign[j]) { sc++; sx ^= v; }
                }
                st.sat_cnt[c] = sc; st.sat_xor[c] = sx;
                if (sc == 0) { st.unsat_pos[c] = st.n_unsat; st.unsat_list[st.n_unsat++] = c; }
                else { st.unsat_pos[c] = -1; if (sc == 1) st.brk_cnt[sx]++; }
            }
            double wtab[256];
            for (int b = 0; b < 256; ++b) wtab[b] = pow(1.0 + (double)b, -2.3);
            double pdl = sat_now_sec() + 0.08;
            if (pdl > deadline) pdl = deadline;
            uint64_t fl = 0;
            while (st.n_unsat > 0) {
                if ((fl & 2047ULL) == 0 && sat_now_sec() >= pdl) break;
                int c = st.unsat_list[sat_rng_next(&rng) % (uint64_t)st.n_unsat];
                const Clause *cl = &cnf->cl[c];
                double w[3], ws = 0.0;
                for (int j = 0; j < cl->len; ++j) {
                    int b = st.brk_cnt[cl->var[j]];
                    w[j] = (b < 256) ? wtab[b] : pow(1.0 + (double)b, -2.3);
                    ws += w[j];
                }
                double r = sat_rng_u01(&rng) * ws, acc = 0.0;
                int pick = cl->len - 1;
                for (int j = 0; j < cl->len; ++j) { acc += w[j]; if (r <= acc) { pick = j; break; } }
                sls_flip(&st, cl->var[pick]);
                fl++;
            }
            if (st.n_unsat == 0 && cnf_count_unsat(cnf, st.val) == 0) {
                memcpy(out_assign, st.val, (size_t)n);
                solved = 1;
            }
            sls_free(&st);
        }
    }

    free(cl_off); free(e_var); free(e_sgn);
    free(eta); free(pp); free(pm); free(zp); free(zm);
    free(mu); free(ext_p); free(ext_m); free(perm); free(cand); free(best_cand);
    return solved;
}

static void generate_corpus_n8a(const char *corpus_dir) {
    ensure_dir(corpus_dir);
    static const char *bart_fams[4] = {"barthel_p105", "barthel_p115", "barthel_p125", "barthel_p140"};
    static const double bart_p0[4]  = {0.105, 0.115, 0.125, 0.140};
    char sub[512];
    for (int pi = 0; pi < 4; ++pi) {
        snprintf(sub, sizeof(sub), "%s/%s", corpus_dir, bart_fams[pi]);
        ensure_dir(sub);
    }
    snprintf(sub, sizeof(sub), "%s/unplanted_hard", corpus_dir); ensure_dir(sub);
    snprintf(sub, sizeof(sub), "%s/unsat_n8a", corpus_dir);      ensure_dir(sub);

    char man_path[512];
    snprintf(man_path, sizeof(man_path), "%s/manifest.csv", corpus_dir);
    FILE *mf = fopen(man_path, "w");
    if (!mf) { fprintf(stderr, "Cannot open %s\n", man_path); exit(1); }
    fprintf(mf, "id,family,size_param,n,m,is_unsat,N_fact,kp,kq,rel_path\n");

    printf("=========================================================================\n");
    printf("[CORPUS_N8A] Generating Below-KS & Hard Unplanted Moonshot Gauntlet\n");
    printf("=========================================================================\n");
    fflush(stdout);

    /* 1. barthel_sub_ks: p0 in {0.105, 0.115, 0.125, 0.140}, n in {800, 1500}, 10 each */
    static const int bart_sizes[2] = {800, 1500};
    const int bart_cnt = 10;
    for (int pi = 0; pi < 4; ++pi) {
        double p0 = bart_p0[pi];
        long long sum_m1 = 0, tot_m1 = 0;
        long long sum_m2 = 0, tot_m2 = 0;
        long long sum_m3 = 0, tot_m3 = 0;
        int planted_fail = 0;

        for (int si = 0; si < 2; ++si) {
            int n = bart_sizes[si];
            int m = (int)llround(4.26 * (double)n);
            for (int i = 0; i < bart_cnt; ++i) {
                uint64_t seed = 0x8A00000000ULL + (uint64_t)(pi + 1) * 1000000ULL
                              + (uint64_t)n * 100ULL + (uint64_t)i;
                CNF cnf;
                gen_barthel_3sat(&cnf, n, m, p0, seed);

                /* Independent statistical verification of 1st, 2nd, 3rd moments (planted wiped!) */
                uint64_t vrng = seed;
                int8_t *planted = (int8_t*)malloc((size_t)n);
                for (int v = 0; v < n; ++v) planted[v] = (sat_rng_next(&vrng) & 1) ? 1 : -1;
                if (cnf_count_unsat(&cnf, planted) != 0) planted_fail++;
                for (int c = 0; c < cnf.m; ++c) {
                    int r0 = cnf.cl[c].sign[0] * planted[cnf.cl[c].var[0]];
                    int r1 = cnf.cl[c].sign[1] * planted[cnf.cl[c].var[1]];
                    int r2 = cnf.cl[c].sign[2] * planted[cnf.cl[c].var[2]];
                    sum_m1 += (r0 + r1 + r2);       tot_m1 += 3;
                    sum_m2 += (r0*r1 + r0*r2 + r1*r2); tot_m2 += 3;
                    sum_m3 += (r0 * r1 * r2);       tot_m3 += 1;
                }
                memset(planted, 0, (size_t)n);
                free(planted);

                char id[128], rel[256], full[512];
                snprintf(id, sizeof(id), "%s_n%d_i%02d", bart_fams[pi], n, i);
                snprintf(rel, sizeof(rel), "%s/%s.cnf", bart_fams[pi], id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                cnf_save_dimacs(&cnf, full);
                fprintf(mf, "%s,%s,%d,%d,%d,0,0,0,0,%s\n", id, bart_fams[pi], n, cnf.n, cnf.m, rel);
                cnf_free(&cnf);
            }
        }
        double emp_m1 = (double)sum_m1 / (double)tot_m1;
        double se_m1  = 1.0 / sqrt((double)tot_m1);
        double emp_m2 = (double)sum_m2 / (double)tot_m2;
        double th_m2  = -(1.0 - 4.0 * p0) / 3.0;
        double emp_m3 = (double)sum_m3 / (double)tot_m3;
        double th_m3  = 4.0 * p0;
        double lam_pl = 2.0 * 4.26 * (1.0 - 4.0 * p0);
        printf("  %-14s (p0=%.3f, lam_pl=%.3f < 5.056): 20 inst | planted_fail=%d | "
               "bias=%+.5f (z=%+.2f) | mu2=%+.4f (th %+.4f) | mu3=%+.4f (th %+.4f)\n",
               bart_fams[pi], p0, lam_pl, planted_fail,
               emp_m1, emp_m1 / se_m1, emp_m2, th_m2, emp_m3, th_m3);
        fflush(stdout);
    }

    /* 2. unplanted_hard: critical random 3-SAT at alpha=4.26, n in {400, 600, 800, 1000}, 10 each */
    static const int unp_sizes[4] = {400, 600, 800, 1000};
    const int unp_cnt = 10;
    uint64_t unp_seed = 0x8A50000001ULL;
    for (int si = 0; si < 4; ++si) {
        int n = unp_sizes[si];
        int m = (int)llround(4.26 * (double)n);
        int found = 0, tried = 0, by_prob = 0, by_rsp = 0;
        int8_t *tmp_a = (int8_t*)malloc((size_t)n);
        while (found < unp_cnt) {
            tried++;
            CNF cnf;
            gen_random_3sat(&cnf, n, m, unp_seed++);
            int ok = 0;
            SolveResult r = solve_probsat(&cnf, tmp_a, 1.5, 0x8AC3A701ULL + (uint64_t)tried * 17ULL);
            if (r.solved && r.verified_unsat == 0) {
                ok = 1; by_prob++;
            } else if (certify_rsp_sat(&cnf, tmp_a, 2.0, 0x8A590001ULL + (uint64_t)tried * 31ULL)) {
                if (cnf_count_unsat(&cnf, tmp_a) == 0) {
                    ok = 1; by_rsp++;
                }
            }
            if (ok) {
                memset(tmp_a, 0, (size_t)n); /* Wipe witness immediately */
                char id[128], rel[256], full[512];
                snprintf(id, sizeof(id), "unphard_n%d_i%02d", n, found);
                snprintf(rel, sizeof(rel), "unplanted_hard/%s.cnf", id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                cnf_save_dimacs(&cnf, full);
                fprintf(mf, "%s,unplanted_hard,%d,%d,%d,0,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
                found++;
            }
            cnf_free(&cnf);
        }
        free(tmp_a);
        printf("  unplanted_hard n=%4d (m=%4d): %d SAT certified out of %d draws (PROBSAT=%d, rSP=%d, acc=%.1f%%)\n",
               n, m, found, tried, by_prob, by_rsp, 100.0 * (double)found / (double)tried);
        fflush(stdout);
    }

    /* 3. unsat_n8a: 10 Kissat-certified UNSAT controls at n=120, alpha=4.50 (m=540) */
    {
        int n = 120, m = 540, cnt = 10;
        int found = 0, tried = 0;
        uint64_t useed = 0x8ADEAD0001ULL;
        while (found < cnt) {
            tried++;
            CNF cnf;
            gen_random_3sat(&cnf, n, m, useed++);
            int st = kissat_check_cnf(&cnf, 5.0);
            if (st == 20) {
                char id[128], rel[256], full[512];
                snprintf(id, sizeof(id), "unsat_n120_i%02d", found);
                snprintf(rel, sizeof(rel), "unsat_n8a/%s.cnf", id);
                snprintf(full, sizeof(full), "%s/%s", corpus_dir, rel);
                cnf_save_dimacs(&cnf, full);
                fprintf(mf, "%s,unsat_n8a,%d,%d,%d,1,0,0,0,%s\n", id, n, cnf.n, cnf.m, rel);
                found++;
            }
            cnf_free(&cnf);
        }
        printf("  unsat_n8a      n=%4d (m=%4d): %d Kissat-4.0.4 certified UNSAT out of %d draws\n",
               n, m, found, tried);
        fflush(stdout);
    }

    fclose(mf);
    printf("[CORPUS_N8A] Frozen 130-instance manifest written to %s\n", man_path);
}

int main(int argc, char **argv) {
    const char *corpus_dir = "corpus_n8a";
    const char *out_json = "logs/probsat_n8a.json";
    const char *wit_jsonl = "logs/probsat_n8a_witnesses.jsonl";
    const char *only_solver = "PROBSAT";
    const char *only_family = NULL;
    double timeout_sec = 2.0;
    int do_gen = 0;
    int do_bench = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--generate") == 0) do_gen = 1;
        else if (strcmp(argv[i], "--bench") == 0) do_bench = 1;
        else if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--witnesses") == 0 && i + 1 < argc) wit_jsonl = argv[++i];
        else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) timeout_sec = atof(argv[++i]);
        else if (strcmp(argv[i], "--solver") == 0 && i + 1 < argc) only_solver = argv[++i];
        else if (strcmp(argv[i], "--family") == 0 && i + 1 < argc) only_family = argv[++i];
    }

    if (do_gen) generate_corpus_n8a(corpus_dir);
    if (do_bench) {
        HarnessSolver solvers[] = {
            {"PROBSAT",     solve_probsat},
            {"WALKSAT_SKC", solve_walksat_skc}
        };
        return harness_run_suite(corpus_dir, out_json, wit_jsonl, timeout_sec,
                                 solvers, 2, only_solver, only_family);
    }
    return 0;
}
