/*
 * gen1_chiral_spinor.c - Gen-1 Track 2 Zero-Cheat 3-SAT Solvers
 *
 * Implements two continuous-phase spinor / catalytic phase-cluster solver families
 * operating strictly on raw DIMACS `const CNF *cnf`:
 *
 *   1. GEN1C_CHIRAL_LLG_SU2:
 *      Bloch-Sphere S^2 (SU(2)) Causal-Wavefront Landau-Lifshitz-Gilbert (LLG)
 *      Chiral Non-Hermitian Spinor Flow.
 *      - Each variable i is a unit spinor S_i = (x_i, y_i, z_i) in S^2 with Boolean
 *        readout sign(z_i).
 *      - Longitudinal effective field B_{i,z} combines dual short/long memcomputing
 *        clause memories (xs_m, xl_m) with min-clause gradient and rigidity.
 *      - Non-reciprocal chiral transverse field (B_{i,x}, B_{i,y}) combines cyclic
 *        transverse curl coupling (j -> (j+1) mod k) with an in-plane equatorial
 *        Dzyaloshinskii-Moriya (DMI) pole-escape field weighted by literal
 *        dissatisfaction d_j, breaking detailed balance and eliminating pole stalls.
 *      - Exact norm-preserving Cayley-Rodrigues SO(3) rotation (zero sin/cos in loop).
 *      - Exact Causal Light-Cone (Active-Wavefront) integration: zero-barrier easy-axis
 *        pole relaxation on unfrustrated quiet spins sleeps dormant clauses/spins
 *        with zero approximation to active dynamics, plus O(deg) incremental UNSAT tracking.
 *
 *   2. GEN1E_CATALYTIC_PHASE_CLUSTER:
 *      Two-Ensemble Continuous-Phase SU(2) Wavefront + Scale-Invariant Continuous-Memory
 *      Metadynamics + Frustrated-Backbone Catalytic Correlated Phase-Cluster Solver.
 *      - Ensemble 0 (Cool Canonical Phase Quench): short causal-wavefront SU(2) chiral LLG
 *        quench followed by clean critical susceptibility descent (cb = 2.3) with targeted
 *        catalytic cluster polish at low UNSAT (u <= 4).
 *      - Ensemble 1 (Deep Continuous-Memory Metadynamics + Catalytic Cluster Tunneling +
 *        SU(2) LLG Re-Coupling): exact fixed-point O(deg) continuous-memory fields
 *        (make_w, break_w) with O(1) rotating-cursor exponential cooling, scale-invariant
 *        dimensionless barrier normalization b_eff = break_w[v] / w_int[c*], reversible
 *        multi-variable catalytic cluster chain tunneling (for parity defect annihilation,
 *        carry-chain propagation, and Barthel glassy domain-wall instantons), and periodic
 *        re-coupling back into continuous SU(2) chiral LLG wavefront bursts.
 *
 * Build:
 *   gcc -O3 -march=native -Wall -Wextra -Werror gen1_chiral_spinor.c -o gen1_chiral_spinor -lm
 * Run:
 *   ./gen1_chiral_spinor --corpus ../corpus --timeout 0.5 \
 *     --out ../logs/gen1_chiral_spinor.json \
 *     --witnesses ../logs/gen1_chiral_spinor_witnesses.jsonl
 */

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "../bench_harness.h"
#pragma GCC diagnostic pop

#define W_SCALE 16

typedef struct {
    float x, y, z, pad;
} SpinF;

typedef struct {
    float bx, by, bz, pad;
} FieldF;

/* ============================================================================
 * Shared Helpers: Spinor Init, DMI LUT, Incremental UNSAT Tracker
 * ============================================================================ */

static void init_dmi_lut(float lut_c[256][3], float lut_s[256][3]) {
    for (int k = 0; k < 256; ++k) {
        double base = 2.39996322972865332 * (double)(k + 1); /* golden angle */
        for (int j = 0; j < 3; ++j) {
            double ang = base + 2.09439510239319549 * (double)j; /* + 2*pi/3 */
            lut_c[k][j] = (float)cos(ang);
            lut_s[k][j] = (float)sin(ang);
        }
    }
}

static void init_spins_s2(int n, SpinF *S, const int8_t *fixed_bc, uint64_t *rng) {
    for (int i = 0; i < n; ++i) {
        if (fixed_bc && fixed_bc[i] != 0) {
            S[i].x = 0.0f;
            S[i].y = 0.0f;
            S[i].z = (float)fixed_bc[i];
        } else {
            double z = 2.0 * sat_rng_u01(rng) - 1.0;
            double r = sqrt(fmax(0.0, 1.0 - z * z));
            double phi = 6.2831853071795864769 * sat_rng_u01(rng);
            S[i].x = (float)(r * cos(phi));
            S[i].y = (float)(r * sin(phi));
            S[i].z = (float)z;
        }
        S[i].pad = 0.0f;
    }
}

typedef struct {
    const CNF *cnf;
    int8_t *sign;
    int *sat_cnt;
    int n_unsat;
} IncUnsat;

static void inc_init(IncUnsat *iu, const CNF *cnf, const SpinF *S) {
    iu->cnf = cnf;
    int n = cnf->n, m = cnf->m;
    iu->sign = (int8_t*)malloc((size_t)n);
    iu->sat_cnt = (int*)calloc((size_t)m, sizeof(int));
    iu->n_unsat = 0;
    for (int i = 0; i < n; ++i) iu->sign[i] = (S[i].z >= 0.0f) ? 1 : -1;
    for (int c = 0; c < m; ++c) {
        int sc = 0;
        const Clause *cl = &cnf->cl[c];
        for (int j = 0; j < cl->len; ++j) {
            if (iu->sign[cl->var[j]] == cl->sign[j]) sc++;
        }
        iu->sat_cnt[c] = sc;
        if (sc == 0) iu->n_unsat++;
    }
}

static inline void inc_flip(IncUnsat *iu, int v, int8_t new_s) {
    const CNF *cnf = iu->cnf;
    iu->sign[v] = new_s;
    int start = cnf->occ_off[v], end = cnf->occ_off[v + 1];
    for (int idx = start; idx < end; ++idx) {
        int c = cnf->occ_cl[idx];
        int sgn = cnf->occ_sign[idx];
        if (new_s == sgn) {
            if (iu->sat_cnt[c] == 0) iu->n_unsat--;
            iu->sat_cnt[c]++;
        } else {
            iu->sat_cnt[c]--;
            if (iu->sat_cnt[c] == 0) iu->n_unsat++;
        }
    }
}

static void inc_free(IncUnsat *iu) {
    free(iu->sign);
    free(iu->sat_cnt);
}

static inline void wake_idx(int idx, int *list, uint8_t *in_list, int *n_list) {
    if (!in_list[idx]) {
        in_list[idx] = 1;
        list[(*n_list)++] = idx;
    }
}

/* ============================================================================
 * SOLVER 1: GEN1C_CHIRAL_LLG_SU2
 * Pure Continuous Bloch-Sphere S^2 (SU(2)) Causal-Wavefront Chiral LLG Flow
 * ============================================================================ */

static SolveResult solve_gen1c_chiral_llg_su2(const CNF *cnf, int8_t *out_assign,
                                              double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    int n = cnf->n, m = cnf->m;
    uint64_t rng = seed ? seed : 0x50211600ULL;

    const float alpha = 8.0f;
    const float beta = 30.0f;
    const float gamma = 0.25f;
    const float delta = 0.05f;
    const float zeta = 0.08f;
    const float eps = 1e-3f;
    const float omega_L = 0.6f;
    const float lambda_G = 1.0f;
    const float chi_curl = 0.35f;
    const float chi_dmi = 0.45f;
    const float k_anis = 3.0f;      /* zero-barrier easy-axis relaxation on quiet spins ONLY */
    const float w_max = 0.45f;
    const float xl_max = 1e4f * (float)m;
    const float unit_pin = 10.0f;
    const float snap_z = 0.996f;

    float lut_c[256][3], lut_s[256][3];
    init_dmi_lut(lut_c, lut_s);

    SpinF  *S = (SpinF*)malloc((size_t)n * sizeof(SpinF));
    FieldF *B = (FieldF*)calloc((size_t)n, sizeof(FieldF));
    float *xs = (float*)malloc((size_t)m * sizeof(float));
    float *xl = (float*)malloc((size_t)m * sizeof(float));
    float *dxs = (float*)malloc((size_t)m * sizeof(float));
    float *dxl = (float*)malloc((size_t)m * sizeof(float));

    int *act_cl = (int*)malloc((size_t)(m + 1) * sizeof(int));
    uint8_t *in_act_cl = (uint8_t*)malloc((size_t)m);
    int n_act_cl = 0;

    int *act_var = (int*)malloc((size_t)(n + 1) * sizeof(int));
    uint8_t *in_act_var = (uint8_t*)malloc((size_t)n);
    uint8_t *pinned = (uint8_t*)calloc((size_t)n, 1);
    int8_t  *fixed_bc = (int8_t*)calloc((size_t)n, 1);
    int n_act_var = 0;

    /* Direct len==1 Dirichlet boundary conditions (no discrete propagation; checks contradictions) */
    int bc_conflict = 0;
    for (int c = 0; c < m; ++c) {
        if (cnf->cl[c].len == 1) {
            int v = cnf->cl[c].var[0];
            int8_t q = (int8_t)cnf->cl[c].sign[0];
            if (fixed_bc[v] == -q) { bc_conflict = 1; break; }
            fixed_bc[v] = q;
        }
    }
    if (bc_conflict) memset(fixed_bc, 0, (size_t)n);

    init_spins_s2(n, S, fixed_bc, &rng);
    for (int i = 0; i < n; ++i) {
        if (fixed_bc[i] != 0) {
            pinned[i] = 1;
            in_act_var[i] = 0;
        } else {
            pinned[i] = 0;
            in_act_var[i] = 1;
            act_var[n_act_var++] = i;
        }
    }
    for (int c = 0; c < m; ++c) {
        xs[c] = 0.5f;
        xl[c] = 1.0f;
        if (cnf->cl[c].len == 1 && fixed_bc[cnf->cl[c].var[0]] == cnf->cl[c].sign[0]) {
            xs[c] = 0.0f;
            in_act_cl[c] = 0;
        } else {
            in_act_cl[c] = 1;
            act_cl[n_act_cl++] = c;
        }
    }

    IncUnsat iu;
    inc_init(&iu, cnf, S);
    res.best_unsat = iu.n_unsat;
    uint64_t steps = 0;
    if (iu.n_unsat == 0) {
        memcpy(out_assign, iu.sign, (size_t)n);
        res.verified_unsat = cnf_count_unsat(cnf, out_assign);
        res.solved = (res.verified_unsat == 0) ? 1 : 0;
        if (res.solved) res.best_unsat = 0;
        goto cleanup;
    }

    float dt = 0.05f;

    while (1) {
        if ((steps & 63ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;

        /* 1. Accumulate longitudinal + chiral non-reciprocal transverse fields from active clauses */
        for (int ai = 0; ai < n_act_cl; ++ai) {
            int c = act_cl[ai];
            const Clause *cl = &cnf->cl[c];
            int k = cl->len;
            float xsm = xs[c], xlm = xl[c];
            float wG = xlm * xsm;
            float wR = (1.0f + zeta * xlm) * (1.0f - xsm);

            if (k == 3) {
                int v0 = cl->var[0], v1 = cl->var[1], v2 = cl->var[2];
                float q0 = (float)cl->sign[0], q1 = (float)cl->sign[1], q2 = (float)cl->sign[2];
                float z0 = S[v0].z, z1 = S[v1].z, z2 = S[v2].z;
                float d0 = 0.5f * (1.0f - q0 * z0);
                float d1 = 0.5f * (1.0f - q1 * z1);
                float d2 = 0.5f * (1.0f - q2 * z2);

                int best_j;
                float min1, min2;
                if (d0 <= d1) {
                    if (d0 <= d2) { best_j = 0; min1 = d0; min2 = (d1 <= d2) ? d1 : d2; }
                    else          { best_j = 2; min1 = d2; min2 = d0; }
                } else {
                    if (d1 <= d2) { best_j = 1; min1 = d1; min2 = (d0 <= d2) ? d0 : d2; }
                    else          { best_j = 2; min1 = d2; min2 = d1; }
                }
                float Cm = min1;

                if (wG > 0.0f) {
                    float wg05 = 0.5f * wG;
                    float f0 = wg05 * q0 * ((best_j == 0) ? min2 : min1);
                    float f1 = wg05 * q1 * ((best_j == 1) ? min2 : min1);
                    float f2 = wg05 * q2 * ((best_j == 2) ? min2 : min1);
                    B[v0].bz += f0; B[v1].bz += f1; B[v2].bz += f2;
                    if (f0 != 0.0f) wake_idx(v0, act_var, in_act_var, &n_act_var);
                    if (f1 != 0.0f) wake_idx(v1, act_var, in_act_var, &n_act_var);
                    if (f2 != 0.0f) wake_idx(v2, act_var, in_act_var, &n_act_var);

                    if (Cm > 1e-4f) {
                        float wc = wG * Cm;
                        float cw0 = wc * d0, cw1 = wc * d1, cw2 = wc * d2;
                        if (cw0 > 1e-5f) wake_idx(v0, act_var, in_act_var, &n_act_var);
                        if (cw1 > 1e-5f) wake_idx(v1, act_var, in_act_var, &n_act_var);
                        if (cw2 > 1e-5f) wake_idx(v2, act_var, in_act_var, &n_act_var);
                        const float *lc = lut_c[c & 255];
                        const float *ls = lut_s[c & 255];
                        B[v0].bx += (chi_curl * cw0) * q0 * S[v1].y + (chi_dmi * cw0) * ls[0] * z1;
                        B[v0].by -= (chi_curl * cw0) * q0 * S[v1].x + (chi_dmi * cw0) * lc[0] * z1;
                        B[v1].bx += (chi_curl * cw1) * q1 * S[v2].y + (chi_dmi * cw1) * ls[1] * z2;
                        B[v1].by -= (chi_curl * cw1) * q1 * S[v2].x + (chi_dmi * cw1) * lc[1] * z2;
                        B[v2].bx += (chi_curl * cw2) * q2 * S[v0].y + (chi_dmi * cw2) * ls[2] * z0;
                        B[v2].by -= (chi_curl * cw2) * q2 * S[v0].x + (chi_dmi * cw2) * lc[2] * z0;
                    }
                }

                if (wR > 0.0f) {
                    int vb = (best_j == 0) ? v0 : ((best_j == 1) ? v1 : v2);
                    float qb = (best_j == 0) ? q0 : ((best_j == 1) ? q1 : q2);
                    float zb = (best_j == 0) ? z0 : ((best_j == 1) ? z1 : z2);
                    if (!pinned[vb] || qb * zb < 0.0f) {
                        B[vb].bz += wR * 0.5f * (qb - zb);
                        wake_idx(vb, act_var, in_act_var, &n_act_var);
                    }
                }

                dxs[c] = beta * (xsm + eps) * (Cm - gamma);
                dxl[c] = alpha * (Cm - delta);
            } else if (k == 2) {
                int v0 = cl->var[0], v1 = cl->var[1];
                float q0 = (float)cl->sign[0], q1 = (float)cl->sign[1];
                float z0 = S[v0].z, z1 = S[v1].z;
                float d0 = 0.5f * (1.0f - q0 * z0);
                float d1 = 0.5f * (1.0f - q1 * z1);
                int best_j = (d0 <= d1) ? 0 : 1;
                float min1 = (best_j == 0) ? d0 : d1;
                float min2 = (best_j == 0) ? d1 : d0;
                float Cm = min1;
                if (wG > 0.0f) {
                    float wg05 = 0.5f * wG;
                    B[v0].bz += wg05 * q0 * ((best_j == 0) ? min2 : min1);
                    B[v1].bz += wg05 * q1 * ((best_j == 1) ? min2 : min1);
                    wake_idx(v0, act_var, in_act_var, &n_act_var);
                    wake_idx(v1, act_var, in_act_var, &n_act_var);
                    if (Cm > 1e-4f) {
                        float wc = wG * Cm;
                        float cw0 = wc * d0, cw1 = wc * d1;
                        const float *lc = lut_c[c & 255];
                        const float *ls = lut_s[c & 255];
                        B[v0].bx += (chi_curl * cw0) * q0 * S[v1].y + (chi_dmi * cw0) * ls[0] * z1;
                        B[v0].by -= (chi_curl * cw0) * q0 * S[v1].x + (chi_dmi * cw0) * lc[0] * z1;
                        B[v1].bx += (chi_curl * cw1) * q1 * S[v0].y + (chi_dmi * cw1) * ls[1] * z0;
                        B[v1].by -= (chi_curl * cw1) * q1 * S[v0].x + (chi_dmi * cw1) * lc[1] * z0;
                    }
                }
                if (wR > 0.0f) {
                    int vb = (best_j == 0) ? v0 : v1;
                    float qb = (best_j == 0) ? q0 : q1;
                    float zb = (best_j == 0) ? z0 : z1;
                    if (!pinned[vb] || qb * zb < 0.0f) {
                        B[vb].bz += wR * 0.5f * (qb - zb);
                        wake_idx(vb, act_var, in_act_var, &n_act_var);
                    }
                }
                dxs[c] = beta * (xsm + eps) * (Cm - gamma);
                dxl[c] = alpha * (Cm - delta);
            } else if (k == 1) {
                int v0 = cl->var[0];
                float q0 = (float)cl->sign[0];
                float d0 = 0.5f * (1.0f - q0 * S[v0].z);
                if (!pinned[v0] || q0 * S[v0].z < 0.0f) {
                    B[v0].bz += unit_pin * (0.5f * wG * q0 + 0.5f * wR * (q0 - S[v0].z) + q0);
                    if (d0 > 1e-4f) {
                        const float *lc = lut_c[c & 255];
                        const float *ls = lut_s[c & 255];
                        B[v0].bx += unit_pin * chi_dmi * d0 * ls[0];
                        B[v0].by -= unit_pin * chi_dmi * d0 * lc[0];
                    }
                    wake_idx(v0, act_var, in_act_var, &n_act_var);
                }
                dxs[c] = beta * (xsm + eps) * (d0 - gamma);
                dxl[c] = alpha * (d0 - delta);
            }
        }

        /* 2. Adaptive global step size over active spins (bounded half-angle <= w_max) */
        float max_om2 = 0.0f;
        for (int vi = 0; vi < n_act_var; ++vi) {
            int i = act_var[vi];
            if (fixed_bc[i] != 0) continue;
            float x = S[i].x, y = S[i].y, z = S[i].z;
            float Bxi = B[i].bx, Byi = B[i].by, Bzi = B[i].bz;
            if (Bxi == 0.0f && Byi == 0.0f && z * Bzi >= 0.0f) Bzi += k_anis * z;
            float cx = y * Bzi - z * Byi;
            float cy = z * Bxi - x * Bzi;
            float cz = x * Byi - y * Bxi;
            float ox = -omega_L * Bxi + lambda_G * cx;
            float oy = -omega_L * Byi + lambda_G * cy;
            float oz = -omega_L * Bzi + lambda_G * cz;
            float om2 = ox * ox + oy * oy + oz * oz;
            if (om2 > max_om2) max_om2 = om2;
        }
        float max_om = sqrtf(max_om2);
        float eff_dt = dt;
        if (0.5f * max_om * eff_dt > w_max) eff_dt = (2.0f * w_max) / max_om;
        if (eff_dt < 1e-6f) eff_dt = 1e-6f;
        if (max_om > 1e-6f) {
            float target = (1.2f * w_max) / max_om;
            if (target > 0.25f) target = 0.25f;
            if (target < 1e-5f) target = 1e-5f;
            dt = 0.8f * dt + 0.2f * target;
        }

        /* 3. Exact norm-preserving Cayley-Rodrigues LLG step on active spins */
        float half_dt = 0.5f * eff_dt;
        int do_renorm = ((steps & 31ULL) == 31ULL);
        int solved_now = 0;
        int new_n_act_var = 0;

        for (int vi = 0; vi < n_act_var; ++vi) {
            int i = act_var[vi];
            if (fixed_bc[i] != 0) {
                B[i].bx = B[i].by = B[i].bz = 0.0f;
                in_act_var[i] = 0;
                continue;
            }
            float x = S[i].x, y = S[i].y, z = S[i].z;
            float Bxi = B[i].bx, Byi = B[i].by, Bzi_ext = B[i].bz;
            int quiet = (Bxi == 0.0f && Byi == 0.0f && z * Bzi_ext >= 0.0f);
            float Bzi = quiet ? (Bzi_ext + k_anis * z) : Bzi_ext;
            B[i].bx = B[i].by = B[i].bz = 0.0f;

            float cx = y * Bzi - z * Byi;
            float cy = z * Bxi - x * Bzi;
            float cz = x * Byi - y * Bxi;

            float wx = half_dt * (-omega_L * Bxi + lambda_G * cx);
            float wy = half_dt * (-omega_L * Byi + lambda_G * cy);
            float wz = half_dt * (-omega_L * Bzi + lambda_G * cz);
            float w2 = wx * wx + wy * wy + wz * wz;

            float tx = wy * z - wz * y;
            float ty = wz * x - wx * z;
            float tz = wx * y - wy * x;

            float ux = wy * tz - wz * ty;
            float uy = wz * tx - wx * tz;
            float uz = wx * ty - wy * tx;

            float inv = 2.0f / (1.0f + w2);
            float nx = x + inv * (tx + ux);
            float ny = y + inv * (ty + uy);
            float nz = z + inv * (tz + uz);

            if (do_renorm) {
                float inv_n = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
                nx *= inv_n; ny *= inv_n; nz *= inv_n;
            }

            int was_pinned = pinned[i];
            float bp2 = Bxi * Bxi + Byi * Byi;
            if (fabsf(nz) >= snap_z && bp2 < 1e-8f && (nz * Bzi_ext >= -1e-6f)) {
                float sz_pole = (nz >= 0.0f) ? 1.0f : -1.0f;
                S[i].x = 0.0f; S[i].y = 0.0f; S[i].z = sz_pole;
                pinned[i] = 1;
                in_act_var[i] = 0;
            } else {
                S[i].x = nx; S[i].y = ny; S[i].z = nz;
                pinned[i] = 0;
                act_var[new_n_act_var++] = i;
                if (was_pinned) {
                    int st = cnf->occ_off[i], en = cnf->occ_off[i + 1];
                    for (int idx = st; idx < en; ++idx) {
                        wake_idx(cnf->occ_cl[idx], act_cl, in_act_cl, &n_act_cl);
                    }
                }
            }

            int8_t ns = (S[i].z >= 0.0f) ? 1 : -1;
            if (ns != iu.sign[i]) {
                inc_flip(&iu, i, ns);
                if (iu.n_unsat < res.best_unsat) res.best_unsat = iu.n_unsat;
                if (iu.n_unsat == 0) {
                    memcpy(out_assign, iu.sign, (size_t)n);
                    solved_now = 1;
                    break;
                }
            }
        }
        n_act_var = new_n_act_var;

        if (solved_now) {
            res.verified_unsat = cnf_count_unsat(cnf, out_assign);
            res.solved = (res.verified_unsat == 0) ? 1 : 0;
            if (res.solved) res.best_unsat = 0;
            steps++;
            break;
        }

        /* 4. Update memories for active clauses and prune dormant clauses */
        int new_n_act_cl = 0;
        for (int ai = 0; ai < n_act_cl; ++ai) {
            int c = act_cl[ai];
            float nxs = xs[c] + eff_dt * dxs[c];
            if (nxs < 0.0f) nxs = 0.0f; else if (nxs > 1.0f) nxs = 1.0f;
            float nxl = xl[c] + eff_dt * dxl[c];
            if (nxl < 1.005f && dxl[c] < 0.0f) nxl = 1.0f;
            if (nxl < 1.0f) nxl = 1.0f; else if (nxl > xl_max) nxl = xl_max;
            xs[c] = nxs;
            xl[c] = nxl;

            int can_sleep = 0;
            if (nxs == 0.0f && nxl <= 1.0f) {
                const Clause *cl = &cnf->cl[c];
                for (int j = 0; j < cl->len; ++j) {
                    int vj = cl->var[j];
                    if (pinned[vj] && iu.sign[vj] == cl->sign[j]) { can_sleep = 1; break; }
                }
            }
            if (can_sleep) in_act_cl[c] = 0;
            else act_cl[new_n_act_cl++] = c;
        }
        n_act_cl = new_n_act_cl;
        steps++;
    }

cleanup:
    res.steps = steps;
    res.elapsed_sec = sat_now_sec() - t0;
    inc_free(&iu);
    free(S); free(B); free(xs); free(xl); free(dxs); free(dxl);
    free(act_cl); free(in_act_cl); free(act_var); free(in_act_var); free(pinned); free(fixed_bc);
    return res;
}

/* ============================================================================
 * SOLVER 2: GEN1E_CATALYTIC_PHASE_CLUSTER
 * Two-Ensemble Continuous-Phase SU(2) Wavefront + Scale-Invariant Continuous
 * Memory Metadynamics + Catalytic Correlated Phase-Cluster Tunneling
 * ============================================================================ */

typedef struct {
    const CNF *cnf;
    int n, m;
    SpinF  *S;
    FieldF *B;
    float  *xs;
    float  *xl;
    float  *dxs;
    float  *dxl;
    int     *act_cl;
    uint8_t *in_act_cl;
    int      n_act_cl;
    int     *act_var;
    uint8_t *in_act_var;
    uint8_t *pinned;
    int      n_act_var;
    int8_t  *fixed_bc;
    int8_t  *val;
    int     *sat_cnt;
    int     *sat_xor;
    int     *brk_cnt;
    int     *unsat_list;
    int     *unsat_pos;
    int      n_unsat;
    int32_t *w_int;
    int64_t *make_w;
    int64_t *break_w;
    int64_t  e_mem;
    int     *w_list;
    int     *w_pos;
    int      n_w_list;
    int      cool_cursor;
    double   cool_acc;
    uint64_t *last_flip;
    int      *vis_stamp;
    int       cur_stamp;
    int      *chain_vars;
    float lut_c[256][3];
    float lut_s[256][3];
    double bw_tab[1024];
    double brk_tab[256];
    int32_t w_cap;
    int cool_shift;
} CatState;

/* Zero-branch unit-clause Dirichlet boundary propagation (returns 1 if UNSAT detected) */
static int cat_compute_dirichlet_bc(const CNF *cnf, int8_t *fixed_bc) {
    int n = cnf->n, m = cnf->m;
    memset(fixed_bc, 0, (size_t)n);
    int *q = (int*)malloc((size_t)(n + 1) * sizeof(int));
    int qh = 0, qt = 0;

    for (int c = 0; c < m; ++c) {
        if (cnf->cl[c].len == 1) {
            int v = cnf->cl[c].var[0];
            int8_t s = (int8_t)cnf->cl[c].sign[0];
            if (fixed_bc[v] == -s) { free(q); return 1; }
            if (fixed_bc[v] == 0) { fixed_bc[v] = s; q[qt++] = v; }
        }
    }
    while (qh < qt) {
        int v = q[qh++];
        int start = cnf->occ_off[v], end = cnf->occ_off[v + 1];
        for (int idx = start; idx < end; ++idx) {
            int c = cnf->occ_cl[idx];
            const Clause *cl = &cnf->cl[c];
            int sat = 0, n_un = 0, last_v = -1;
            int8_t last_s = 0;
            for (int j = 0; j < cl->len; ++j) {
                int u = cl->var[j];
                int8_t s = (int8_t)cl->sign[j];
                if (fixed_bc[u] == s) { sat = 1; break; }
                if (fixed_bc[u] == 0) { n_un++; last_v = u; last_s = s; }
            }
            if (sat) continue;
            if (n_un == 0) { free(q); return 1; }
            if (n_un == 1) { fixed_bc[last_v] = last_s; q[qt++] = last_v; }
        }
    }
    free(q);
    return 0;
}

static void cat_sync_from_continuous(CatState *st, int clean_quench_w) {
    const CNF *cnf = st->cnf;
    int n = st->n, m = st->m;
    int32_t w_cap = st->w_cap;
    memset(st->brk_cnt, 0, (size_t)n * sizeof(int));
    memset(st->make_w, 0, (size_t)n * sizeof(int64_t));
    memset(st->break_w, 0, (size_t)n * sizeof(int64_t));
    st->n_unsat = 0;
    st->n_w_list = 0;
    st->cool_cursor = 0;
    st->cool_acc = 0.0;
    st->e_mem = 0;

    for (int i = 0; i < n; ++i) {
        st->val[i] = (st->fixed_bc[i] != 0) ? st->fixed_bc[i] : ((st->S[i].z >= 0.0f) ? 1 : -1);
    }
    for (int c = 0; c < m; ++c) {
        const Clause *cl = &cnf->cl[c];
        int sc = 0, sx = 0;
        for (int j = 0; j < cl->len; ++j) {
            int v = cl->var[j];
            if (st->val[v] == cl->sign[j]) { sc++; sx ^= v; }
        }
        st->sat_cnt[c] = sc;
        st->sat_xor[c] = sx;

        int32_t wi;
        if (clean_quench_w) {
            wi = W_SCALE;
        } else {
            wi = (int32_t)lroundf(st->xl[c] * (float)W_SCALE);
            if (wi < W_SCALE) wi = W_SCALE;
            if (wi > w_cap) wi = w_cap;
        }
        st->w_int[c] = wi;
        if (wi > W_SCALE) {
            st->w_pos[c] = st->n_w_list;
            st->w_list[st->n_w_list++] = c;
        } else {
            st->w_pos[c] = -1;
        }

        if (sc == 0) {
            st->unsat_pos[c] = st->n_unsat;
            st->unsat_list[st->n_unsat++] = c;
            st->e_mem += wi;
            for (int j = 0; j < cl->len; ++j) st->make_w[cl->var[j]] += wi;
        } else {
            st->unsat_pos[c] = -1;
            if (sc == 1) {
                st->brk_cnt[sx]++;
                st->break_w[sx] += wi;
            }
        }
    }
}

static inline void cat_flip(CatState *st, int v) {
    const CNF *cnf = st->cnf;
    int8_t new_val = -st->val[v];
    st->val[v] = new_val;
    int start = cnf->occ_off[v], end = cnf->occ_off[v + 1];
    for (int idx = start; idx < end; ++idx) {
        int c = cnf->occ_cl[idx];
        int sgn = cnf->occ_sign[idx];
        int sc = st->sat_cnt[c];
        int32_t wi = st->w_int[c];
        if (new_val == sgn) {
            if (sc == 0) {
                int pos = st->unsat_pos[c];
                int last_c = st->unsat_list[--st->n_unsat];
                st->unsat_list[pos] = last_c;
                st->unsat_pos[last_c] = pos;
                st->unsat_pos[c] = -1;
                st->e_mem -= wi;
                const Clause *cl = &cnf->cl[c];
                for (int j = 0; j < cl->len; ++j) st->make_w[cl->var[j]] -= wi;
                st->brk_cnt[v]++;
                st->break_w[v] += wi;
            } else if (sc == 1) {
                int u = st->sat_xor[c];
                st->brk_cnt[u]--;
                st->break_w[u] -= wi;
            }
            st->sat_cnt[c] = sc + 1;
            st->sat_xor[c] ^= v;
        } else {
            st->sat_cnt[c] = sc - 1;
            st->sat_xor[c] ^= v;
            if (sc == 1) {
                st->brk_cnt[v]--;
                st->break_w[v] -= wi;
                st->unsat_pos[c] = st->n_unsat;
                st->unsat_list[st->n_unsat++] = c;
                st->e_mem += wi;
                const Clause *cl = &cnf->cl[c];
                for (int j = 0; j < cl->len; ++j) st->make_w[cl->var[j]] += wi;
            } else if (sc == 2) {
                int u = st->sat_xor[c];
                st->brk_cnt[u]++;
                st->break_w[u] += wi;
            }
        }
    }
}

static inline void cat_add_clause_w(CatState *st, int c, int32_t dw) {
    int32_t old_w = st->w_int[c];
    int32_t new_w = old_w + dw;
    if (new_w < W_SCALE) new_w = W_SCALE;
    if (new_w > st->w_cap) new_w = st->w_cap;
    int32_t diff = new_w - old_w;
    if (diff == 0) return;
    st->w_int[c] = new_w;
    if (new_w > W_SCALE && st->w_pos[c] < 0) {
        st->w_pos[c] = st->n_w_list;
        st->w_list[st->n_w_list++] = c;
    } else if (new_w == W_SCALE && st->w_pos[c] >= 0) {
        int pos = st->w_pos[c];
        int last_c = st->w_list[--st->n_w_list];
        st->w_list[pos] = last_c;
        st->w_pos[last_c] = pos;
        st->w_pos[c] = -1;
    }
    int sc = st->sat_cnt[c];
    if (sc == 0) {
        st->e_mem += diff;
        const Clause *cl = &st->cnf->cl[c];
        for (int j = 0; j < cl->len; ++j) st->make_w[cl->var[j]] += diff;
    } else if (sc == 1) {
        st->break_w[st->sat_xor[c]] += diff;
    }
}

static inline void cat_cool_step(CatState *st, int n_ops) {
    int shift = st->cool_shift;
    for (int k = 0; k < n_ops && st->n_w_list > 0; ++k) {
        if (st->cool_cursor >= st->n_w_list) st->cool_cursor = 0;
        int c = st->w_list[st->cool_cursor];
        int32_t exc = st->w_int[c] - W_SCALE;
        int32_t dec = exc >> shift;
        if (dec < W_SCALE / 2) dec = W_SCALE / 2;
        int prev_n = st->n_w_list;
        cat_add_clause_w(st, c, -dec);
        if (st->n_w_list == prev_n) st->cool_cursor++;
    }
}

static void cat_sync_to_continuous(CatState *st, uint64_t *rng) {
    const CNF *cnf = st->cnf;
    int n = st->n, m = st->m;
    memset(st->B, 0, (size_t)n * sizeof(FieldF));
    st->n_act_cl = 0;
    st->n_act_var = 0;

    for (int i = 0; i < n; ++i) {
        if (st->fixed_bc[i] != 0) {
            st->S[i].x = 0.0f; st->S[i].y = 0.0f; st->S[i].z = (float)st->fixed_bc[i];
            st->pinned[i] = 1; st->in_act_var[i] = 0;
        } else {
            float sz = (float)st->val[i];
            if (st->make_w[i] > 0) {
                double phi = 6.2831853071795864769 * sat_rng_u01(rng);
                st->S[i].x = 0.65f * (float)cos(phi);
                st->S[i].y = 0.65f * (float)sin(phi);
                st->S[i].z = sz * 0.76f;
                st->pinned[i] = 0;
                st->in_act_var[i] = 1;
                st->act_var[st->n_act_var++] = i;
            } else {
                st->S[i].x = 0.0f; st->S[i].y = 0.0f; st->S[i].z = sz;
                st->pinned[i] = 1; st->in_act_var[i] = 0;
            }
        }
    }
    for (int c = 0; c < m; ++c) {
        float xlm = (float)st->w_int[c] / (float)W_SCALE;
        st->xl[c] = xlm;
        st->xs[c] = (st->sat_cnt[c] == 0) ? 0.75f : 0.0f;
        if (st->sat_cnt[c] == 0 || xlm > 1.01f) {
            st->in_act_cl[c] = 1; st->act_cl[st->n_act_cl++] = c;
        } else {
            int any_unpin = 0;
            const Clause *cl = &cnf->cl[c];
            for (int j = 0; j < cl->len; ++j) if (!st->pinned[cl->var[j]]) { any_unpin = 1; break; }
            if (any_unpin) { st->in_act_cl[c] = 1; st->act_cl[st->n_act_cl++] = c; }
            else st->in_act_cl[c] = 0;
        }
    }
}

static int cat_run_llg_burst(CatState *st, int max_steps, double t0, double timeout_sec,
                             uint64_t *total_steps, int *best_unsat, int8_t *out_assign) {
    const CNF *cnf = st->cnf;
    int n = st->n;
    const float alpha = 8.0f, beta = 30.0f, gamma = 0.25f, delta = 0.05f, zeta = 0.05f, eps = 1e-3f;
    const float omega_L = 0.6f, lambda_G = 1.0f, chi_curl = 0.35f, chi_dmi = 0.45f, k_anis = 3.0f;
    const float w_max = 0.45f, snap_z = 0.996f;
    const float xl_max = (float)st->w_cap / (float)W_SCALE;

    float dt = 0.05f;
    for (int step = 0; step < max_steps; ++step) {
        if ((step & 63) == 0 && sat_now_sec() - t0 >= timeout_sec) return 0;

        for (int ai = 0; ai < st->n_act_cl; ++ai) {
            int c = st->act_cl[ai];
            const Clause *cl = &cnf->cl[c];
            int k = cl->len;
            float xsm = st->xs[c], xlm = st->xl[c];
            float wG = xlm * xsm;
            float wR = (1.0f + zeta * xlm) * (1.0f - xsm);

            if (k == 3) {
                int v0 = cl->var[0], v1 = cl->var[1], v2 = cl->var[2];
                float q0 = (float)cl->sign[0], q1 = (float)cl->sign[1], q2 = (float)cl->sign[2];
                float z0 = st->S[v0].z, z1 = st->S[v1].z, z2 = st->S[v2].z;
                float d0 = 0.5f * (1.0f - q0 * z0);
                float d1 = 0.5f * (1.0f - q1 * z1);
                float d2 = 0.5f * (1.0f - q2 * z2);
                int best_j; float min1, min2;
                if (d0 <= d1) {
                    if (d0 <= d2) { best_j = 0; min1 = d0; min2 = (d1 <= d2) ? d1 : d2; }
                    else          { best_j = 2; min1 = d2; min2 = d0; }
                } else {
                    if (d1 <= d2) { best_j = 1; min1 = d1; min2 = (d0 <= d2) ? d0 : d2; }
                    else          { best_j = 2; min1 = d2; min2 = d1; }
                }
                float Cm = min1;
                if (wG > 0.0f) {
                    float wg05 = 0.5f * wG;
                    float f0 = wg05 * q0 * ((best_j == 0) ? min2 : min1);
                    float f1 = wg05 * q1 * ((best_j == 1) ? min2 : min1);
                    float f2 = wg05 * q2 * ((best_j == 2) ? min2 : min1);
                    st->B[v0].bz += f0; st->B[v1].bz += f1; st->B[v2].bz += f2;
                    if (f0 != 0.0f) wake_idx(v0, st->act_var, st->in_act_var, &st->n_act_var);
                    if (f1 != 0.0f) wake_idx(v1, st->act_var, st->in_act_var, &st->n_act_var);
                    if (f2 != 0.0f) wake_idx(v2, st->act_var, st->in_act_var, &st->n_act_var);
                    if (Cm > 1e-4f) {
                        float wc = wG * Cm;
                        float cw0 = wc * d0, cw1 = wc * d1, cw2 = wc * d2;
                        if (cw0 > 1e-5f) wake_idx(v0, st->act_var, st->in_act_var, &st->n_act_var);
                        if (cw1 > 1e-5f) wake_idx(v1, st->act_var, st->in_act_var, &st->n_act_var);
                        if (cw2 > 1e-5f) wake_idx(v2, st->act_var, st->in_act_var, &st->n_act_var);
                        const float *lc = st->lut_c[c & 255];
                        const float *ls = st->lut_s[c & 255];
                        st->B[v0].bx += (chi_curl * cw0) * q0 * st->S[v1].y + (chi_dmi * cw0) * ls[0] * z1;
                        st->B[v0].by -= (chi_curl * cw0) * q0 * st->S[v1].x + (chi_dmi * cw0) * lc[0] * z1;
                        st->B[v1].bx += (chi_curl * cw1) * q1 * st->S[v2].y + (chi_dmi * cw1) * ls[1] * z2;
                        st->B[v1].by -= (chi_curl * cw1) * q1 * st->S[v2].x + (chi_dmi * cw1) * lc[1] * z2;
                        st->B[v2].bx += (chi_curl * cw2) * q2 * st->S[v0].y + (chi_dmi * cw2) * ls[2] * z0;
                        st->B[v2].by -= (chi_curl * cw2) * q2 * st->S[v0].x + (chi_dmi * cw2) * lc[2] * z0;
                    }
                }
                if (wR > 0.0f) {
                    int vb = (best_j == 0) ? v0 : ((best_j == 1) ? v1 : v2);
                    float qb = (best_j == 0) ? q0 : ((best_j == 1) ? q1 : q2);
                    float zb = (best_j == 0) ? z0 : ((best_j == 1) ? z1 : z2);
                    if (!st->pinned[vb] || qb * zb < 0.0f) {
                        st->B[vb].bz += wR * 0.5f * (qb - zb);
                        wake_idx(vb, st->act_var, st->in_act_var, &st->n_act_var);
                    }
                }
                st->dxs[c] = beta * (xsm + eps) * (Cm - gamma);
                st->dxl[c] = alpha * (Cm - delta);
            } else if (k == 2) {
                int v0 = cl->var[0], v1 = cl->var[1];
                float q0 = (float)cl->sign[0], q1 = (float)cl->sign[1];
                float z0 = st->S[v0].z, z1 = st->S[v1].z;
                float d0 = 0.5f * (1.0f - q0 * z0), d1 = 0.5f * (1.0f - q1 * z1);
                int best_j = (d0 <= d1) ? 0 : 1;
                float min1 = (best_j == 0) ? d0 : d1;
                float min2 = (best_j == 0) ? d1 : d0;
                float Cm = min1;
                if (wG > 0.0f) {
                    float wg05 = 0.5f * wG;
                    st->B[v0].bz += wg05 * q0 * ((best_j == 0) ? min2 : min1);
                    st->B[v1].bz += wg05 * q1 * ((best_j == 1) ? min2 : min1);
                    wake_idx(v0, st->act_var, st->in_act_var, &st->n_act_var);
                    wake_idx(v1, st->act_var, st->in_act_var, &st->n_act_var);
                    if (Cm > 1e-4f) {
                        float wc = wG * Cm;
                        const float *lc = st->lut_c[c & 255];
                        const float *ls = st->lut_s[c & 255];
                        st->B[v0].bx += (chi_curl * wc * d0) * q0 * st->S[v1].y + (chi_dmi * wc * d0) * ls[0] * z1;
                        st->B[v0].by -= (chi_curl * wc * d0) * q0 * st->S[v1].x + (chi_dmi * wc * d0) * lc[0] * z1;
                        st->B[v1].bx += (chi_curl * wc * d1) * q1 * st->S[v0].y + (chi_dmi * wc * d1) * ls[1] * z0;
                        st->B[v1].by -= (chi_curl * wc * d1) * q1 * st->S[v0].x + (chi_dmi * wc * d1) * lc[1] * z0;
                    }
                }
                if (wR > 0.0f) {
                    int vb = (best_j == 0) ? v0 : v1;
                    float qb = (best_j == 0) ? q0 : q1;
                    float zb = (best_j == 0) ? z0 : z1;
                    if (!st->pinned[vb] || qb * zb < 0.0f) {
                        st->B[vb].bz += wR * 0.5f * (qb - zb);
                        wake_idx(vb, st->act_var, st->in_act_var, &st->n_act_var);
                    }
                }
                st->dxs[c] = beta * (xsm + eps) * (Cm - gamma);
                st->dxl[c] = alpha * (Cm - delta);
            } else {
                st->dxs[c] = 0.0f; st->dxl[c] = 0.0f;
            }
        }

        float max_om2 = 0.0f;
        for (int vi = 0; vi < st->n_act_var; ++vi) {
            int i = st->act_var[vi];
            if (st->fixed_bc[i] != 0) continue;
            float x = st->S[i].x, y = st->S[i].y, z = st->S[i].z;
            float Bxi = st->B[i].bx, Byi = st->B[i].by, Bzi = st->B[i].bz;
            if (Bxi == 0.0f && Byi == 0.0f && z * Bzi >= 0.0f) Bzi += k_anis * z;
            float cx = y * Bzi - z * Byi, cy = z * Bxi - x * Bzi, cz = x * Byi - y * Bxi;
            float ox = -omega_L * Bxi + lambda_G * cx;
            float oy = -omega_L * Byi + lambda_G * cy;
            float oz = -omega_L * Bzi + lambda_G * cz;
            float om2 = ox * ox + oy * oy + oz * oz;
            if (om2 > max_om2) max_om2 = om2;
        }
        float max_om = sqrtf(max_om2);
        float eff_dt = dt;
        if (0.5f * max_om * eff_dt > w_max) eff_dt = (2.0f * w_max) / max_om;
        if (eff_dt < 1e-6f) eff_dt = 1e-6f;
        if (max_om > 1e-6f) {
            float target = (1.2f * w_max) / max_om;
            if (target > 0.25f) target = 0.25f;
            if (target < 1e-5f) target = 1e-5f;
            dt = 0.8f * dt + 0.2f * target;
        }

        float half_dt = 0.5f * eff_dt;
        int do_renorm = ((step & 31) == 31);
        int new_nv = 0;
        for (int vi = 0; vi < st->n_act_var; ++vi) {
            int i = st->act_var[vi];
            if (st->fixed_bc[i] != 0) {
                st->B[i].bx = st->B[i].by = st->B[i].bz = 0.0f;
                st->in_act_var[i] = 0;
                continue;
            }
            float x = st->S[i].x, y = st->S[i].y, z = st->S[i].z;
            float Bxi = st->B[i].bx, Byi = st->B[i].by, Bzi_ext = st->B[i].bz;
            int quiet = (Bxi == 0.0f && Byi == 0.0f && z * Bzi_ext >= 0.0f);
            float Bzi = quiet ? (Bzi_ext + k_anis * z) : Bzi_ext;
            st->B[i].bx = st->B[i].by = st->B[i].bz = 0.0f;

            float cx = y * Bzi - z * Byi, cy = z * Bxi - x * Bzi, cz = x * Byi - y * Bxi;
            float wx = half_dt * (-omega_L * Bxi + lambda_G * cx);
            float wy = half_dt * (-omega_L * Byi + lambda_G * cy);
            float wz = half_dt * (-omega_L * Bzi + lambda_G * cz);
            float w2 = wx * wx + wy * wy + wz * wz;

            float tx = wy * z - wz * y, ty = wz * x - wx * z, tz = wx * y - wy * x;
            float ux = wy * tz - wz * ty, uy = wz * tx - wx * tz, uz = wx * ty - wy * tx;
            float inv = 2.0f / (1.0f + w2);
            float nx = x + inv * (tx + ux), ny = y + inv * (ty + uy), nz = z + inv * (tz + uz);
            if (do_renorm) {
                float inv_n = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
                nx *= inv_n; ny *= inv_n; nz *= inv_n;
            }

            int was_pinned = st->pinned[i];
            if (fabsf(nz) >= snap_z && (Bxi * Bxi + Byi * Byi) < 1e-8f && (nz * Bzi_ext >= -1e-6f)) {
                float szp = (nz >= 0.0f) ? 1.0f : -1.0f;
                st->S[i].x = 0.0f; st->S[i].y = 0.0f; st->S[i].z = szp;
                st->pinned[i] = 1; st->in_act_var[i] = 0;
            } else {
                st->S[i].x = nx; st->S[i].y = ny; st->S[i].z = nz;
                st->pinned[i] = 0; st->act_var[new_nv++] = i;
                if (was_pinned) {
                    int s0 = cnf->occ_off[i], e0 = cnf->occ_off[i + 1];
                    for (int idx = s0; idx < e0; ++idx) {
                        wake_idx(cnf->occ_cl[idx], st->act_cl, st->in_act_cl, &st->n_act_cl);
                    }
                }
            }
            int8_t ns = (st->S[i].z >= 0.0f) ? 1 : -1;
            if (ns != st->val[i]) {
                cat_flip(st, i);
                if (st->n_unsat < *best_unsat) *best_unsat = st->n_unsat;
                if (st->n_unsat == 0) {
                    memcpy(out_assign, st->val, (size_t)n);
                    (*total_steps)++;
                    return 1;
                }
            }
        }
        st->n_act_var = new_nv;

        int new_nc = 0;
        for (int ai = 0; ai < st->n_act_cl; ++ai) {
            int c = st->act_cl[ai];
            float nxs = st->xs[c] + eff_dt * st->dxs[c];
            if (nxs < 0.0f) nxs = 0.0f; else if (nxs > 1.0f) nxs = 1.0f;
            float nxl = st->xl[c] + eff_dt * st->dxl[c];
            if (nxl < 1.005f && st->dxl[c] < 0.0f) nxl = 1.0f;
            if (nxl < 1.0f) nxl = 1.0f; else if (nxl > xl_max) nxl = xl_max;
            st->xs[c] = nxs; st->xl[c] = nxl;
            int can_sleep = 0;
            if (nxs == 0.0f && nxl <= 1.0f) {
                const Clause *cl = &cnf->cl[c];
                for (int j = 0; j < cl->len; ++j) {
                    int vj = cl->var[j];
                    if (st->pinned[vj] && st->val[vj] == cl->sign[j]) { can_sleep = 1; break; }
                }
            }
            if (can_sleep) st->in_act_cl[c] = 0;
            else st->act_cl[new_nc++] = c;
        }
        st->n_act_cl = new_nc;
        (*total_steps)++;
    }
    return 0;
}

/* Reversible Multi-Variable Catalytic Correlated Phase-Cluster Tunnel Operator */
static int catalytic_cluster_tunnel(CatState *st, int seed_c, int max_depth,
                                    uint64_t step_now, uint64_t *rng) {
    const CNF *cnf = st->cnf;
    int u0 = st->n_unsat;
    int64_t e0 = st->e_mem;
    int stamp = ++st->cur_stamp;
    int depth = 0;
    int c_cur = seed_c;

    while (depth < max_depth) {
        const Clause *cl = &cnf->cl[c_cur];
        int best_v = -1;
        int64_t best_sc = -9223372036854775800LL;
        uint64_t best_age = 0;

        for (int j = 0; j < cl->len; ++j) {
            int v = cl->var[j];
            if (st->fixed_bc[v] != 0 || st->vis_stamp[v] == stamp) continue;
            int64_t sc = st->make_w[v] - st->break_w[v];
            uint64_t age = step_now - st->last_flip[v];
            if (sc > best_sc || (sc == best_sc && age > best_age)) {
                best_sc = sc; best_age = age; best_v = v;
            }
        }
        if (best_v < 0) break;

        st->vis_stamp[best_v] = stamp;
        st->chain_vars[depth++] = best_v;
        cat_flip(st, best_v);

        if (st->n_unsat == 0) return 2;

        if (st->n_unsat < u0 || (st->n_unsat == u0 && st->e_mem < e0)) {
            for (int d = 0; d < depth; ++d) {
                int v = st->chain_vars[d];
                st->last_flip[v] = step_now;
                float nx = -st->S[v].y, ny = st->S[v].x;
                st->S[v].x = nx; st->S[v].y = ny; st->S[v].z = -st->S[v].z;
            }
            return 1;
        }

        int next_c = -1;
        int32_t best_cw = -1;
        int s0 = cnf->occ_off[best_v], e_off = cnf->occ_off[best_v + 1];
        for (int idx = s0; idx < e_off; ++idx) {
            int c2 = cnf->occ_cl[idx];
            if (st->sat_cnt[c2] == 0) {
                int32_t w2 = st->w_int[c2];
                if (w2 > best_cw || (w2 == best_cw && (sat_rng_next(rng) & 1))) {
                    best_cw = w2; next_c = c2;
                }
            }
        }
        if (next_c < 0) {
            if (st->n_unsat <= 0) break;
            next_c = st->unsat_list[sat_rng_next(rng) % (uint64_t)st->n_unsat];
        }
        c_cur = next_c;
    }

    for (int d = depth - 1; d >= 0; --d) {
        cat_flip(st, st->chain_vars[d]);
    }
    return 0;
}

static SolveResult solve_gen1e_catalytic_phase_cluster(const CNF *cnf, int8_t *out_assign,
                                                       double timeout_sec, uint64_t seed) {
    double t0 = sat_now_sec();
    SolveResult res = {0, 0, -1, 0.0, 0, cnf->m};
    int n = cnf->n, m = cnf->m;
    uint64_t rng = seed ? seed : 0xCA7A171CULL;

    const int llg_init_budget = 40000;
    const int llg_burst_budget = 80000;
    const int cool_steps_n = 700;
    const int flood_epoch_n = 1200;
    const int bursts_per_rst = 2;
    const int32_t w_inc = 10;
    const int32_t w_cap = 192;
    const double cool_ratio = 0.55;
    const int cool_shift = 2;
    const int cluster_depth = 16;
    const int cluster_period = 48;
    const int cluster_low_per = 20;
    const int cool_cl_per = 48;
    const int all_unsat_mem = 6;
    const double cb = 2.3;
    const double cm = 0.20;
    const double p_maxw = 0.25;
    const double p_greedy = 0.40;
    const double p_noise = 0.02;

    CatState st;
    memset(&st, 0, sizeof(st));
    st.cnf = cnf; st.n = n; st.m = m;
    st.w_cap = w_cap; st.cool_shift = cool_shift;
    st.S = (SpinF*)malloc((size_t)n * sizeof(SpinF));
    st.B = (FieldF*)calloc((size_t)n, sizeof(FieldF));
    st.xs = (float*)malloc((size_t)m * sizeof(float));
    st.xl = (float*)malloc((size_t)m * sizeof(float));
    st.dxs = (float*)malloc((size_t)m * sizeof(float));
    st.dxl = (float*)malloc((size_t)m * sizeof(float));
    st.act_cl = (int*)malloc((size_t)(m + 1) * sizeof(int));
    st.in_act_cl = (uint8_t*)malloc((size_t)m);
    st.act_var = (int*)malloc((size_t)(n + 1) * sizeof(int));
    st.in_act_var = (uint8_t*)malloc((size_t)n);
    st.pinned = (uint8_t*)calloc((size_t)n, 1);
    st.fixed_bc = (int8_t*)calloc((size_t)n, 1);

    st.val = (int8_t*)malloc((size_t)n);
    st.sat_cnt = (int*)calloc((size_t)m, sizeof(int));
    st.sat_xor = (int*)calloc((size_t)m, sizeof(int));
    st.brk_cnt = (int*)calloc((size_t)n, sizeof(int));
    st.unsat_list = (int*)malloc((size_t)(m + 1) * sizeof(int));
    st.unsat_pos = (int*)malloc((size_t)m * sizeof(int));
    st.w_int = (int32_t*)malloc((size_t)m * sizeof(int32_t));
    st.make_w = (int64_t*)calloc((size_t)n, sizeof(int64_t));
    st.break_w = (int64_t*)calloc((size_t)n, sizeof(int64_t));
    st.w_list = (int*)malloc((size_t)(m + 1) * sizeof(int));
    st.w_pos = (int*)malloc((size_t)m * sizeof(int));
    st.last_flip = (uint64_t*)calloc((size_t)n, sizeof(uint64_t));
    st.vis_stamp = (int*)calloc((size_t)n, sizeof(int));
    st.chain_vars = (int*)malloc((size_t)(cluster_depth + 32) * sizeof(int));

    init_dmi_lut(st.lut_c, st.lut_s);
    for (int b = 0; b < 1024; ++b) st.bw_tab[b] = pow(1.0 + (double)b * 0.25, -cb);
    for (int b = 0; b < 256; ++b)  st.brk_tab[b] = pow(1.0 + (double)b, -cb);

    if (cat_compute_dirichlet_bc(cnf, st.fixed_bc)) {
        res.unsat_proven = 1;
        res.best_unsat = 1;
        goto cleanup;
    }

    int llg_init_steps = (m > 0) ? (llg_init_budget / m) : 0;
    if (llg_init_steps < 12) llg_init_steps = 12;
    if (llg_init_steps > 180) llg_init_steps = 180;
    int llg_burst_steps = (m > 0) ? (llg_burst_budget / m) : 0;
    if (llg_burst_steps < 15) llg_burst_steps = 15;
    if (llg_burst_steps > 160) llg_burst_steps = 160;

    uint64_t cool_lim_base = (uint64_t)cool_steps_n * (uint64_t)n;
    if (cool_lim_base < 15000ULL) cool_lim_base = 15000ULL;
    uint64_t flood_epoch = (uint64_t)flood_epoch_n * (uint64_t)n;
    if (flood_epoch < 60000ULL) flood_epoch = 60000ULL;

    uint64_t total_steps = 0;
    uint64_t local_min_cnt = 0;
    int cycle_idx = 0;

    while (sat_now_sec() - t0 < timeout_sec) {
        init_spins_s2(n, st.S, st.fixed_bc, &rng);
        st.n_act_cl = 0; st.n_act_var = 0;
        memset(st.B, 0, (size_t)n * sizeof(FieldF));
        for (int i = 0; i < n; ++i) {
            if (st.fixed_bc[i] != 0) { st.pinned[i] = 1; st.in_act_var[i] = 0; }
            else { st.pinned[i] = 0; st.in_act_var[i] = 1; st.act_var[st.n_act_var++] = i; }
        }
        for (int c = 0; c < m; ++c) {
            st.xs[c] = 0.5f; st.xl[c] = 1.0f;
            if (cnf->cl[c].len == 1 && st.fixed_bc[cnf->cl[c].var[0]] == cnf->cl[c].sign[0]) {
                st.xs[c] = 0.0f; st.in_act_cl[c] = 0;
            } else {
                st.in_act_cl[c] = 1; st.act_cl[st.n_act_cl++] = c;
            }
        }
        cat_sync_from_continuous(&st, 1);
        if (st.n_unsat < res.best_unsat) res.best_unsat = st.n_unsat;
        if (st.n_unsat == 0) {
            memcpy(out_assign, st.val, (size_t)n);
            res.verified_unsat = cnf_count_unsat(cnf, out_assign);
            res.solved = (res.verified_unsat == 0) ? 1 : 0;
            if (res.solved) res.best_unsat = 0;
            break;
        }

        if (cat_run_llg_burst(&st, llg_init_steps, t0, timeout_sec,
                              &total_steps, &res.best_unsat, out_assign)) {
            res.verified_unsat = cnf_count_unsat(cnf, out_assign);
            res.solved = (res.verified_unsat == 0) ? 1 : 0;
            if (res.solved) res.best_unsat = 0;
            break;
        }
        cat_sync_from_continuous(&st, 1);
        if (st.n_unsat < res.best_unsat) res.best_unsat = st.n_unsat;
        if (st.n_unsat == 0) {
            memcpy(out_assign, st.val, (size_t)n);
            res.verified_unsat = cnf_count_unsat(cnf, out_assign);
            res.solved = (res.verified_unsat == 0) ? 1 : 0;
            if (res.solved) res.best_unsat = 0;
            break;
        }

        int solved_flag = 0;

        /* ENSEMBLE 0: Cool Canonical Phase Quench + Low-u Catalytic Polish */
        uint64_t cool_lim = (cycle_idx == 0) ? cool_lim_base : (cool_lim_base / 2);
        uint64_t c_steps = 0;
        uint64_t cool_polish_cnt = 0;

        while (c_steps < cool_lim) {
            if ((total_steps & 4095ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;
            if (st.n_unsat == 0) { solved_flag = 1; break; }

            int c_star = st.unsat_list[sat_rng_next(&rng) % (uint64_t)st.n_unsat];
            if (st.n_unsat <= 4) {
                cool_polish_cnt++;
                if (cool_polish_cnt % (uint64_t)cool_cl_per == 0) {
                    int tr = catalytic_cluster_tunnel(&st, c_star, cluster_depth, total_steps, &rng);
                    if (tr == 2) { solved_flag = 1; break; }
                    if (tr == 1) {
                        total_steps++; c_steps++;
                        if (st.n_unsat < res.best_unsat) res.best_unsat = st.n_unsat;
                        continue;
                    }
                }
            }

            const Clause *cl = &cnf->cl[c_star];
            int k = cl->len;
            double ws[3], wsum = 0.0;
            int cand[3], nc = 0;
            for (int j = 0; j < k; ++j) {
                int v = cl->var[j];
                if (st.fixed_bc[v] != 0) continue;
                cand[nc] = v;
                int b = st.brk_cnt[v];
                ws[nc] = (b < 256) ? st.brk_tab[b] : pow(1.0 + (double)b, -cb);
                wsum += ws[nc];
                nc++;
            }
            if (nc == 0) break;
            double r = sat_rng_u01(&rng) * wsum;
            double acc = 0.0;
            int picked_v = cand[nc - 1];
            for (int j = 0; j < nc; ++j) {
                acc += ws[j];
                if (r <= acc) { picked_v = cand[j]; break; }
            }
            cat_flip(&st, picked_v);
            st.last_flip[picked_v] = total_steps;
            total_steps++; c_steps++;
            if (st.n_unsat < res.best_unsat) res.best_unsat = st.n_unsat;
            if (st.n_unsat == 0) { solved_flag = 1; break; }
        }

        if (solved_flag) {
            if (st.n_unsat == 0) memcpy(out_assign, st.val, (size_t)n);
            res.verified_unsat = cnf_count_unsat(cnf, out_assign);
            res.solved = (res.verified_unsat == 0) ? 1 : 0;
            if (res.solved) res.best_unsat = 0;
            break;
        }
        if (sat_now_sec() - t0 >= timeout_sec) break;

        /* ENSEMBLE 1: Deep Continuous-Memory Metadynamics + Catalytic Cluster Tunneling + LLG */
        int burst_idx = 0;
        int ep_best_u = st.n_unsat;
        uint64_t stag_steps = 0;

        while (burst_idx <= bursts_per_rst) {
            if ((total_steps & 4095ULL) == 0 && sat_now_sec() - t0 >= timeout_sec) break;
            if (st.n_unsat == 0) { solved_flag = 1; break; }

            int c_star;
            if (st.n_unsat >= 2 && sat_rng_u01(&rng) < p_maxw) {
                int c1 = st.unsat_list[sat_rng_next(&rng) % (uint64_t)st.n_unsat];
                int c2 = st.unsat_list[sat_rng_next(&rng) % (uint64_t)st.n_unsat];
                c_star = (st.w_int[c1] >= st.w_int[c2]) ? c1 : c2;
            } else {
                c_star = st.unsat_list[sat_rng_next(&rng) % (uint64_t)st.n_unsat];
            }

            const Clause *cl = &cnf->cl[c_star];
            int k = cl->len;

            int free_v = -1;
            int best_pos_v = -1;
            int64_t best_pos_sc = 0;
            uint64_t best_pos_age = 0;
            int cand_v[3];
            int n_cand = 0;

            for (int j = 0; j < k; ++j) {
                int v = cl->var[j];
                if (st.fixed_bc[v] != 0) continue;
                cand_v[n_cand++] = v;
                uint64_t age = total_steps - st.last_flip[v];
                if (st.brk_cnt[v] == 0) {
                    if (free_v < 0 || age > (total_steps - st.last_flip[free_v])) free_v = v;
                }
                int64_t sc = st.make_w[v] - st.break_w[v];
                if (sc > 0 && (sc > best_pos_sc || (sc == best_pos_sc && age > best_pos_age))) {
                    best_pos_sc = sc; best_pos_age = age; best_pos_v = v;
                }
            }
            if (n_cand == 0) break;

            int picked_v = -1;
            int tunneled = 0;

            if (free_v >= 0) {
                picked_v = free_v;
            } else if (best_pos_v >= 0 && sat_rng_u01(&rng) < p_greedy) {
                picked_v = best_pos_v;
            } else {
                local_min_cnt++;

                uint64_t per = (st.n_unsat <= 6) ? (uint64_t)cluster_low_per : (uint64_t)cluster_period;
                if (local_min_cnt % per == 0) {
                    int depth = (st.n_unsat <= 6) ? (cluster_depth + 4) : cluster_depth;
                    int tr = catalytic_cluster_tunnel(&st, c_star, depth, total_steps, &rng);
                    if (tr == 2) { solved_flag = 1; break; }
                    if (tr == 1) { tunneled = 1; }
                }

                if (!tunneled) {
                    if (best_pos_v < 0) {
                        int n_heated = 1;
                        if (st.n_unsat <= all_unsat_mem) {
                            n_heated = st.n_unsat;
                            for (int u = 0; u < st.n_unsat; ++u)
                                cat_add_clause_w(&st, st.unsat_list[u], w_inc);
                        } else {
                            cat_add_clause_w(&st, c_star, w_inc);
                        }
                        st.cool_acc += cool_ratio * (double)n_heated;
                        int n_cool = (int)st.cool_acc;
                        if (n_cool > 0) {
                            st.cool_acc -= (double)n_cool;
                            cat_cool_step(&st, n_cool);
                        }
                    }

                    if (sat_rng_u01(&rng) < p_noise) {
                        picked_v = cand_v[sat_rng_next(&rng) % (uint64_t)n_cand];
                    } else {
                        double inv_wc = 1.0 / (double)st.w_int[c_star];
                        double ws[3], wsum = 0.0;
                        for (int j = 0; j < n_cand; ++j) {
                            int v = cand_v[j];
                            double beff = (double)st.break_w[v] * inv_wc;
                            int bi = (int)(beff * 4.0 + 0.5);
                            double w = (bi < 1024) ? st.bw_tab[bi] : pow(1.0 + beff, -cb);
                            w *= (1.0 + cm * ((double)st.make_w[v] * inv_wc - 1.0));
                            ws[j] = w;
                            wsum += w;
                        }
                        double r = sat_rng_u01(&rng) * wsum;
                        double acc = 0.0;
                        picked_v = cand_v[n_cand - 1];
                        for (int j = 0; j < n_cand; ++j) {
                            acc += ws[j];
                            if (r <= acc) { picked_v = cand_v[j]; break; }
                        }
                    }
                }
            }

            if (!tunneled && picked_v >= 0) {
                cat_flip(&st, picked_v);
                st.last_flip[picked_v] = total_steps;
            }

            total_steps++;
            stag_steps++;
            if (st.n_unsat < res.best_unsat) res.best_unsat = st.n_unsat;
            if (st.n_unsat < ep_best_u) { ep_best_u = st.n_unsat; stag_steps = 0; }
            if (st.n_unsat == 0) { solved_flag = 1; break; }

            if (stag_steps >= flood_epoch) {
                burst_idx++;
                stag_steps = 0;
                if (burst_idx <= bursts_per_rst) {
                    cat_sync_to_continuous(&st, &rng);
                    if (cat_run_llg_burst(&st, llg_burst_steps, t0, timeout_sec,
                                          &total_steps, &res.best_unsat, out_assign)) {
                        solved_flag = 1;
                        break;
                    }
                    cat_sync_from_continuous(&st, 0);
                    if (st.n_unsat < res.best_unsat) res.best_unsat = st.n_unsat;
                    ep_best_u = st.n_unsat;
                    if (st.n_unsat == 0) { solved_flag = 1; break; }
                }
            }
        }

        if (solved_flag) {
            if (st.n_unsat == 0) memcpy(out_assign, st.val, (size_t)n);
            res.verified_unsat = cnf_count_unsat(cnf, out_assign);
            res.solved = (res.verified_unsat == 0) ? 1 : 0;
            if (res.solved) res.best_unsat = 0;
            break;
        }
        cycle_idx++;
    }

    res.steps = total_steps;

cleanup:
    res.elapsed_sec = sat_now_sec() - t0;
    free(st.S); free(st.B); free(st.xs); free(st.xl); free(st.dxs); free(st.dxl);
    free(st.act_cl); free(st.in_act_cl); free(st.act_var); free(st.in_act_var);
    free(st.pinned); free(st.fixed_bc);
    free(st.val); free(st.sat_cnt); free(st.sat_xor); free(st.brk_cnt);
    free(st.unsat_list); free(st.unsat_pos);
    free(st.w_int); free(st.make_w); free(st.break_w);
    free(st.w_list); free(st.w_pos);
    free(st.last_flip); free(st.vis_stamp); free(st.chain_vars);
    return res;
}

int main(int argc, char **argv) {
    const char *corpus_dir = "../corpus";
    const char *out_json = "../logs/gen1_chiral_spinor.json";
    const char *witness_jsonl = "../logs/gen1_chiral_spinor_witnesses.jsonl";
    const char *only_solver = NULL;
    const char *only_family = NULL;
    double timeout_sec = 0.5;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--corpus") == 0 && i + 1 < argc) corpus_dir = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (strcmp(argv[i], "--witnesses") == 0 && i + 1 < argc) witness_jsonl = argv[++i];
        else if (strcmp(argv[i], "--solver") == 0 && i + 1 < argc) only_solver = argv[++i];
        else if (strcmp(argv[i], "--family") == 0 && i + 1 < argc) only_family = argv[++i];
        else if (strcmp(argv[i], "--timeout") == 0 && i + 1 < argc) timeout_sec = atof(argv[++i]);
    }

    HarnessSolver solvers[] = {
        {"GEN1C_CHIRAL_LLG_SU2",          solve_gen1c_chiral_llg_su2},
        {"GEN1E_CATALYTIC_PHASE_CLUSTER", solve_gen1e_catalytic_phase_cluster}
    };
    return harness_run_suite(corpus_dir, out_json, witness_jsonl, timeout_sec,
                             solvers, 2, only_solver, only_family);
}
