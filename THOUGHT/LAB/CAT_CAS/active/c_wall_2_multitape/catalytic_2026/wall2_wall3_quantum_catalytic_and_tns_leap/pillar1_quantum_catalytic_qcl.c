#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    double re;
    double im;
} cpx;

static inline cpx c_add(cpx a, cpx b) {
    cpx r = {a.re + b.re, a.im + b.im};
    return r;
}

static inline cpx c_mul(cpx a, cpx b) {
    cpx r = {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
    return r;
}

static inline cpx c_conj(cpx a) {
    cpx r = {a.re, -a.im};
    return r;
}

static inline double c_abs2(cpx a) {
    return a.re * a.re + a.im * a.im;
}

static uint64_t splitmix64_next(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double rand_u01(uint64_t *state) {
    uint64_t v = splitmix64_next(state) >> 11;
    return (double)v * (1.0 / 9007199254740992.0);
}

static void rand_gauss_pair(uint64_t *state, double *g1, double *g2) {
    double u1 = rand_u01(state);
    double u2 = rand_u01(state);
    if (u1 < 1e-15) {
        u1 = 1e-15;
    }
    double rad = sqrt(-2.0 * log(u1));
    double ang = 2.0 * M_PI * u2;
    *g1 = rad * cos(ang);
    *g2 = rad * sin(ang);
}

static void make_haar_state(int n_cat, uint64_t seed, cpx *tau) {
    int dim = 1 << n_cat;
    uint64_t st = seed;
    double norm2 = 0.0;
    for (int i = 0; i < dim; ++i) {
        double a = 0.0, b = 0.0;
        rand_gauss_pair(&st, &a, &b);
        tau[i].re = a;
        tau[i].im = b;
        norm2 += a * a + b * b;
    }
    double inv = 1.0 / sqrt(norm2);
    for (int i = 0; i < dim; ++i) {
        tau[i].re *= inv;
        tau[i].im *= inv;
    }
}

/* Qubit indexing:
 * Bits [0 .. n_cat - 1] = catalytic register |tau>
 * Bits [n_cat .. m - 1] = clean work/input/target register |w>
 */
static void init_product_state(int m, int n_cat, const cpx *work_sv, const cpx *tau, cpx *sv) {
    int dim_c = 1 << n_cat;
    int dim_w = 1 << (m - n_cat);
    for (int w = 0; w < dim_w; ++w) {
        for (int c = 0; c < dim_c; ++c) {
            sv[(w << n_cat) | c] = c_mul(work_sv[w], tau[c]);
        }
    }
}

static void apply_1q(cpx *sv, int m, int q, const cpx U[2][2]) {
    int dim = 1 << m;
    int bit = 1 << q;
    for (int i = 0; i < dim; ++i) {
        if ((i & bit) == 0) {
            int j = i | bit;
            cpx a0 = sv[i];
            cpx a1 = sv[j];
            sv[i] = c_add(c_mul(U[0][0], a0), c_mul(U[0][1], a1));
            sv[j] = c_add(c_mul(U[1][0], a0), c_mul(U[1][1], a1));
        }
    }
}

static void apply_c1q(cpx *sv, int m, int ctrl, int target, const cpx U[2][2]) {
    int dim = 1 << m;
    int cbit = 1 << ctrl;
    int tbit = 1 << target;
    for (int i = 0; i < dim; ++i) {
        if ((i & cbit) != 0 && (i & tbit) == 0) {
            int j = i | tbit;
            cpx a0 = sv[i];
            cpx a1 = sv[j];
            sv[i] = c_add(c_mul(U[0][0], a0), c_mul(U[0][1], a1));
            sv[j] = c_add(c_mul(U[1][0], a0), c_mul(U[1][1], a1));
        }
    }
}

static void make_rz(double theta, cpx U[2][2]) {
    double c = cos(0.5 * theta);
    double s = sin(0.5 * theta);
    U[0][0].re = c;   U[0][0].im = -s;
    U[0][1].re = 0.0; U[0][1].im = 0.0;
    U[1][0].re = 0.0; U[1][0].im = 0.0;
    U[1][1].re = c;   U[1][1].im = s;
}

static void make_rx(double theta, cpx U[2][2]) {
    double c = cos(0.5 * theta);
    double s = sin(0.5 * theta);
    U[0][0].re = c;   U[0][0].im = 0.0;
    U[0][1].re = 0.0; U[0][1].im = -s;
    U[1][0].re = 0.0; U[1][0].im = -s;
    U[1][1].re = c;   U[1][1].im = 0.0;
}

static void make_h(cpx U[2][2]) {
    double inv = 1.0 / sqrt(2.0);
    U[0][0].re = inv;  U[0][0].im = 0.0;
    U[0][1].re = inv;  U[0][1].im = 0.0;
    U[1][0].re = inv;  U[1][0].im = 0.0;
    U[1][1].re = -inv; U[1][1].im = 0.0;
}

/* Balanced SU(2) unitary-commutator catalytic controlled rotation:
 * axis == 0: R_z(theta) = [R_z(theta/2), R_x(pi)]
 * axis == 1: R_x(theta) = [R_x(theta/2), R_z(pi)]
 * Uses ZERO clean ancillas and 1 opaque catalytic qubit cat_q.
 */
static void apply_qcl_balanced(
    cpx *sv, int m, const int *ctrls, int deg, int cat_q,
    double theta, int axis, int skip_uncompute, int *gate_count
) {
    if (deg <= 0) {
        return;
    }
    if (deg == 1) {
        cpx U[2][2];
        if (axis == 0) {
            make_rz(theta, U);
        } else {
            make_rx(theta, U);
        }
        apply_c1q(sv, m, ctrls[0], cat_q, U);
        (*gate_count) += 1;
        return;
    }
    int left = deg / 2;
    int right = deg - left;
    int other_axis = 1 - axis;
    apply_qcl_balanced(sv, m, ctrls, left, cat_q, 0.5 * theta, axis, 0, gate_count);
    apply_qcl_balanced(sv, m, ctrls + left, right, cat_q, M_PI, other_axis, 0, gate_count);
    if (!skip_uncompute) {
        apply_qcl_balanced(sv, m, ctrls, left, cat_q, -0.5 * theta, axis, 0, gate_count);
        apply_qcl_balanced(sv, m, ctrls + left, right, cat_q, -M_PI, other_axis, 0, gate_count);
    }
}

/* Linear-chain SU(2) commutator controlled R_z(theta):
 * Gate count G_lin(D) = 3 * 2^{D-1} - 2.
 */
static void apply_qcl_linear(
    cpx *sv, int m, const int *ctrls, int deg, int cat_q,
    double theta, int *gate_count
) {
    if (deg <= 0) {
        return;
    }
    if (deg == 1) {
        cpx U[2][2];
        make_rz(theta, U);
        apply_c1q(sv, m, ctrls[0], cat_q, U);
        (*gate_count) += 1;
        return;
    }
    cpx Rx_p[2][2], Rx_m[2][2];
    make_rx(M_PI, Rx_p);
    make_rx(-M_PI, Rx_m);
    apply_qcl_linear(sv, m, ctrls, deg - 1, cat_q, 0.5 * theta, gate_count);
    apply_c1q(sv, m, ctrls[deg - 1], cat_q, Rx_p);
    (*gate_count) += 1;
    apply_qcl_linear(sv, m, ctrls, deg - 1, cat_q, -0.5 * theta, gate_count);
    apply_c1q(sv, m, ctrls[deg - 1], cat_q, Rx_m);
    (*gate_count) += 1;
}

/* Compute exact catalytic fidelity F(|tau_init>, rho_{tau,final}) and purity Tr(rho^2). */
static void measure_catalytic_fidelity(
    const cpx *sv, int m, int n_cat, const cpx *tau_init,
    double *out_fidelity, double *out_purity
) {
    int dim_c = 1 << n_cat;
    int dim_w = 1 << (m - n_cat);
    double fid = 0.0;
    for (int w = 0; w < dim_w; ++w) {
        cpx ov = {0.0, 0.0};
        for (int c = 0; c < dim_c; ++c) {
            ov = c_add(ov, c_mul(c_conj(tau_init[c]), sv[(w << n_cat) | c]));
        }
        fid += c_abs2(ov);
    }
    double purity = 0.0;
    for (int c1 = 0; c1 < dim_c; ++c1) {
        for (int c2 = 0; c2 < dim_c; ++c2) {
            cpx rho = {0.0, 0.0};
            for (int w = 0; w < dim_w; ++w) {
                rho = c_add(rho, c_mul(sv[(w << n_cat) | c1], c_conj(sv[(w << n_cat) | c2])));
            }
            purity += c_abs2(rho);
        }
    }
    *out_fidelity = fid;
    *out_purity = purity;
}

/* Measure entanglement entropy of catalytic state |tau> across half-split (c/2 vs c - c/2).
 * Uses exact purity S_2 = -log2(Tr(rho_A^2)) as a fast, exact entanglement witness.
 */
static double measure_tau_renyi2(const cpx *tau, int n_cat) {
    if (n_cat < 2) {
        return 0.0;
    }
    int n_a = n_cat / 2;
    int n_b = n_cat - n_a;
    int dim_a = 1 << n_a;
    int dim_b = 1 << n_b;
    double purity = 0.0;
    for (int a1 = 0; a1 < dim_a; ++a1) {
        for (int a2 = 0; a2 < dim_a; ++a2) {
            cpx rho = {0.0, 0.0};
            for (int b = 0; b < dim_b; ++b) {
                rho = c_add(rho, c_mul(tau[(a1 << n_b) | b], c_conj(tau[(a2 << n_b) | b])));
            }
            purity += c_abs2(rho);
        }
    }
    return -log2(purity);
}

/* Exact recursive gate count for height-h TreeEval with degree-D nodes:
 * Each node composes D child outputs via balanced SU(2) commutator.
 * Base case h=0: 1 leaf query (single controlled rotation).
 */
static long long qcl_treeeval_gates(int deg, int height) {
    int bal_gates = 1;
    if (deg == 1) bal_gates = 1;
    else if (deg == 2) bal_gates = 4;
    else if (deg == 3) bal_gates = 10;
    else if (deg == 4) bal_gates = 16;
    long long total = 1;
    for (int i = 0; i < height; ++i) {
        total *= (long long)bal_gates;
    }
    return total;
}

static long long classical_ut3_gates(int deg, int height) {
    long long base = 1;
    for (int i = 0; i < deg; ++i) {
        base *= 4;
    }
    long long total = 1;
    for (int i = 0; i < height; ++i) {
        total *= base;
    }
    return total;
}

/* Compute exact Toffoli / Feistel target-flip error vs ideal classical truth table:
 * Target qubit is top bit (m - 1); inputs are bits [n_cat .. n_cat + deg - 1].
 * Ideal action: |t, x> |tau> -> |t XOR (x_0 & ... & x_{deg-1}), x> |tau>.
 */
static double verify_feistel_toffoli(
    int m, int n_cat, int deg, uint64_t seed, int use_balanced, int skip_uncompute,
    int *out_gates, double *out_fidelity, double *out_purity, double *out_tau_s2,
    cpx *out_sv_sample, int sample_len
) {
    int dim = 1 << m;
    int dim_c = 1 << n_cat;
    int n_work = m - n_cat;
    int dim_w = 1 << n_work;
    cpx *tau = (cpx *)calloc((size_t)dim_c, sizeof(cpx));
    cpx *work = (cpx *)calloc((size_t)dim_w, sizeof(cpx));
    cpx *sv = (cpx *)calloc((size_t)dim, sizeof(cpx));
    cpx *ideal = (cpx *)calloc((size_t)dim, sizeof(cpx));

    make_haar_state(n_cat, seed, tau);
    *out_tau_s2 = measure_tau_renyi2(tau, n_cat);

    /* Uniform superposition over all clean work states |w> so every truth-table row is tested simultaneously! */
    double inv_w = 1.0 / sqrt((double)dim_w);
    for (int w = 0; w < dim_w; ++w) {
        work[w].re = inv_w;
        work[w].im = 0.0;
    }
    init_product_state(m, n_cat, work, tau, sv);

    /* Build ideal statevector */
    int target_local = n_work - 1;
    int mask_deg = (1 << deg) - 1;
    for (int w = 0; w < dim_w; ++w) {
        int prod = ((w & mask_deg) == mask_deg) ? 1 : 0;
        int w_out = w ^ (prod << target_local);
        for (int c = 0; c < dim_c; ++c) {
            ideal[(w_out << n_cat) | c] = c_mul(work[w], tau[c]);
        }
    }

    int target_q = m - 1;
    int ctrls[16];
    for (int i = 0; i < deg; ++i) {
        ctrls[i] = n_cat + i;
    }
    ctrls[deg] = target_q;

    cpx Hmat[2][2];
    make_h(Hmat);
    int gates = 0;

    apply_1q(sv, m, target_q, Hmat);
    gates += 1;
    if (use_balanced) {
        apply_qcl_balanced(sv, m, ctrls, deg + 1, 0, 2.0 * M_PI, 0, skip_uncompute, &gates);
    } else {
        apply_qcl_linear(sv, m, ctrls, deg + 1, 0, 2.0 * M_PI, &gates);
    }
    apply_1q(sv, m, target_q, Hmat);
    gates += 1;

    measure_catalytic_fidelity(sv, m, n_cat, tau, out_fidelity, out_purity);

    double max_err = 0.0;
    for (int i = 0; i < dim; ++i) {
        double dr = sv[i].re - ideal[i].re;
        double di = sv[i].im - ideal[i].im;
        double err = sqrt(dr * dr + di * di);
        if (err > max_err) {
            max_err = err;
        }
    }

    if (out_sv_sample != NULL) {
        int lim = sample_len < dim ? sample_len : dim;
        for (int i = 0; i < lim; ++i) {
            out_sv_sample[i] = sv[i];
        }
    }

    *out_gates = gates;
    free(tau);
    free(work);
    free(sv);
    free(ideal);
    return max_err;
}

/* Bilinear / degree-2 TreeEval & TM block transition on m qubits:
 * Evaluates f(x) = (x0 & x1) XOR (x2 & x3) into target qubit using 0 clean ancillas
 * and 1 opaque catalytic qubit (reused across both bilinear terms).
 */
static double verify_bilinear_treeeval_tm(
    int m, int n_cat, uint64_t seed, int *out_gates,
    double *out_fidelity, double *out_purity
) {
    int dim = 1 << m;
    int dim_c = 1 << n_cat;
    int n_work = m - n_cat;
    int dim_w = 1 << n_work;
    cpx *tau = (cpx *)calloc((size_t)dim_c, sizeof(cpx));
    cpx *work = (cpx *)calloc((size_t)dim_w, sizeof(cpx));
    cpx *sv = (cpx *)calloc((size_t)dim, sizeof(cpx));
    cpx *ideal = (cpx *)calloc((size_t)dim, sizeof(cpx));

    make_haar_state(n_cat, seed, tau);
    double inv_w = 1.0 / sqrt((double)dim_w);
    for (int w = 0; w < dim_w; ++w) {
        work[w].re = inv_w;
        work[w].im = 0.0;
    }
    init_product_state(m, n_cat, work, tau, sv);

    int target_local = n_work - 1;
    int n_pairs = (n_work - 1) / 2;
    for (int w = 0; w < dim_w; ++w) {
        int acc = 0;
        for (int p = 0; p < n_pairs; ++p) {
            int b0 = (w >> (2 * p)) & 1;
            int b1 = (w >> (2 * p + 1)) & 1;
            acc ^= (b0 & b1);
        }
        int w_out = w ^ (acc << target_local);
        for (int c = 0; c < dim_c; ++c) {
            ideal[(w_out << n_cat) | c] = c_mul(work[w], tau[c]);
        }
    }

    int target_q = m - 1;
    cpx Hmat[2][2];
    make_h(Hmat);
    int gates = 0;
    apply_1q(sv, m, target_q, Hmat);
    gates += 1;
    for (int p = 0; p < n_pairs; ++p) {
        int ctrls[3] = {n_cat + 2 * p, n_cat + 2 * p + 1, target_q};
        apply_qcl_balanced(sv, m, ctrls, 3, p % n_cat, 2.0 * M_PI, 0, 0, &gates);
    }
    apply_1q(sv, m, target_q, Hmat);
    gates += 1;

    measure_catalytic_fidelity(sv, m, n_cat, tau, out_fidelity, out_purity);

    double max_err = 0.0;
    for (int i = 0; i < dim; ++i) {
        double dr = sv[i].re - ideal[i].re;
        double di = sv[i].im - ideal[i].im;
        double err = sqrt(dr * dr + di * di);
        if (err > max_err) {
            max_err = err;
        }
    }
    *out_gates = gates;
    free(tau);
    free(work);
    free(sv);
    free(ideal);
    return max_err;
}

int main(void) {
    printf("{\n");
    printf("  \"pillar\": \"pillar1_quantum_catalytic_qcl\",\n");

    /* 1. Statevector scaling sweep m = 4, 6, 8, 10 (cross-check samples for m=4, 6) */
    int m_list[4] = {4, 6, 8, 10};
    int ncat_list[4] = {2, 3, 4, 5};
    int deg_list[4] = {1, 2, 3, 4};

    printf("  \"statevector_sweep\": [\n");
    cpx sample_m4[16];
    cpx sample_m6[64];
    for (int idx = 0; idx < 4; ++idx) {
        int m = m_list[idx];
        int n_cat = ncat_list[idx];
        int deg = deg_list[idx];
        uint64_t seed = 0x1122334455667700ULL + (uint64_t)m;
        int g_bal = 0, g_lin = 0;
        double fid_bal = 0.0, pur_bal = 0.0, tau_s2 = 0.0;
        double fid_lin = 0.0, pur_lin = 0.0, dummy_s2 = 0.0;
        cpx *sptr = (m == 4) ? sample_m4 : ((m == 6) ? sample_m6 : NULL);
        int slen = (m == 4) ? 16 : ((m == 6) ? 64 : 0);

        double err_bal = verify_feistel_toffoli(
            m, n_cat, deg, seed, 1, 0, &g_bal, &fid_bal, &pur_bal, &tau_s2, sptr, slen
        );
        double err_lin = verify_feistel_toffoli(
            m, n_cat, deg, seed, 0, 0, &g_lin, &fid_lin, &pur_lin, &dummy_s2, NULL, 0
        );

        printf("    {\n");
        printf("      \"m_qubits\": %d,\n", m);
        printf("      \"n_catalytic\": %d,\n", n_cat);
        printf("      \"n_clean_work\": %d,\n", m - n_cat);
        printf("      \"clean_ancillas_used\": 0,\n");
        printf("      \"degree_D\": %d,\n", deg);
        printf("      \"tau_entanglement_renyi2_bits\": %.12f,\n", tau_s2);
        printf("      \"balanced_commutator_gates\": %d,\n", g_bal);
        printf("      \"linear_commutator_gates\": %d,\n", g_lin);
        printf("      \"catalytic_fidelity\": %.15f,\n", fid_bal);
        printf("      \"catalytic_purity\": %.15f,\n", pur_bal);
        printf("      \"max_statevector_error_balanced\": %.3e,\n", err_bal);
        printf("      \"max_statevector_error_linear\": %.3e\n", err_lin);
        printf("    }%s\n", (idx < 3) ? "," : "");
    }
    printf("  ],\n");

    /* 2. Bilinear TreeEval / TM block transition test (m=6, 8, 10) */
    printf("  \"bilinear_treeeval_tm\": [\n");
    int bm_list[3] = {6, 8, 10};
    int bnc_list[3] = {1, 3, 5};
    for (int idx = 0; idx < 3; ++idx) {
        int m = bm_list[idx];
        int n_cat = bnc_list[idx];
        int gates = 0;
        double fid = 0.0, pur = 0.0;
        double err = verify_bilinear_treeeval_tm(
            m, n_cat, 0xABCD0000ULL + (uint64_t)m, &gates, &fid, &pur
        );
        printf("    {\"m_qubits\": %d, \"n_catalytic\": %d, \"bilinear_pairs\": %d, \"gates\": %d, \"fidelity\": %.15f, \"purity\": %.15f, \"max_err\": %.3e}%s\n",
            m, n_cat, (m - n_cat - 1) / 2, gates, fid, pur, err, (idx < 2) ? "," : "");
    }
    printf("  ],\n");

    /* 3. Uncomputation barrier control: skip uncompute on m=6, D=2 and m=8, D=3 */
    printf("  \"entanglement_uncomputation_barrier_control\": [\n");
    int cm_list[2] = {6, 8};
    int cnc_list[2] = {3, 4};
    int cd_list[2] = {2, 3};
    for (int idx = 0; idx < 2; ++idx) {
        int g_skip = 0;
        double fid_skip = 0.0, pur_skip = 0.0, tau_s2 = 0.0;
        double err_skip = verify_feistel_toffoli(
            cm_list[idx], cnc_list[idx], cd_list[idx],
            0x1122334455667700ULL + (uint64_t)cm_list[idx],
            1, 1, &g_skip, &fid_skip, &pur_skip, &tau_s2, NULL, 0
        );
        printf("    {\"m_qubits\": %d, \"degree_D\": %d, \"gates_without_uncompute\": %d, \"fidelity_collapsed\": %.12f, \"purity_collapsed\": %.12f, \"statevector_error\": %.6f}%s\n",
            cm_list[idx], cd_list[idx], g_skip, fid_skip, pur_skip, err_skip, (idx < 1) ? "," : "");
    }
    printf("  ],\n");

    /* 4. Nonlinear degree-D x height-h scaling table: QCL vs classical UT_3 */
    printf("  \"nonlinear_degree_height_scaling\": [\n");
    int row = 0;
    int total_rows = 4 * 2;
    for (int d = 1; d <= 4; ++d) {
        for (int h = 2; h <= 3; ++h) {
            long long qcl_g = qcl_treeeval_gates(d, h);
            long long ut3_g = classical_ut3_gates(d, h);
            double ratio = (double)ut3_g / (double)qcl_g;
            row++;
            printf("    {\"degree_D\": %d, \"height_h\": %d, \"qcl_commutator_gates\": %lld, \"classical_ut3_gates\": %lld, \"gate_reduction_factor\": %.4f, \"clean_ancillas_qcl\": 0, \"clean_ancillas_ut3\": 0}%s\n",
                d, h, qcl_g, ut3_g, ratio, (row < total_rows) ? "," : "");
        }
    }
    printf("  ],\n");

    /* 5. Exact statevector samples for Python cmath cross-check (m=4 and m=6) */
    printf("  \"crosscheck_m4_amplitudes\": [");
    for (int i = 0; i < 16; ++i) {
        printf("[%.15e, %.15e]%s", sample_m4[i].re, sample_m4[i].im, (i < 15) ? ", " : "");
    }
    printf("],\n");
    printf("  \"crosscheck_m6_amplitudes\": [");
    for (int i = 0; i < 64; ++i) {
        printf("[%.15e, %.15e]%s", sample_m6[i].re, sample_m6[i].im, (i < 63) ? ", " : "");
    }
    printf("]\n");
    printf("}\n");
    return 0;
}
