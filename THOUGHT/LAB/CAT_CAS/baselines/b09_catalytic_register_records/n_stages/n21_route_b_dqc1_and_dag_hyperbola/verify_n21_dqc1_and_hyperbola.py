#!/usr/bin/env python3
"""
verify_n21_dqc1_and_hyperbola.py

Stage N21: Route B (DQC1 / Unital Thermal-Channel Entropic DQC) and DAG Hyperbola
Obstructions (Catalytic Parking One-Time-Pad Wall, Hyperbola Invariance, Min-Entropy
Bleed Ceiling, Superposed-Query Decoherence, and Programmable Boundary Conjugation)
-- End-to-End Executable Verification Suite (Python 3 stdlib only, pure 7-bit ASCII).

FRAME: bridge
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Track 1-3 (Hyperbola & Parking Obstructions): finite catalytic parking encoders
    P : {0,1}^w x {0,1}^c -> {0,1}^a x {0,1}^c (per-x injective, zero microstate
    restoration) at (w=4, a=2, c=3), plus quantum unital mixed-unitary encoders on
    D = 2^(a+c) = 8 with M = 2^w = 8 messages and explicit POVMs
  - Track 4 (Unital Thermal-Channel Entropic DQC): 3-step classical-query recursion on
    S_stack x C (S_stack = 1, C = 3, dim = 16, |Bad| = 1, eps_0 = 0.125) driven by an
    irreversible random-Pauli / mixed-unitary thermal scrambling channel Phi_u(I_C) = I_C
    with ZERO U^dagger microstate restoration
  - Negative Control A: q = 1 qubit trace-preserving reset channel
    Phi_reset(rho) = |0><0| tensor Tr_q(rho) iterated over t = 0, 1, 2, 3 calls on
    c = 3 (dim = 8) with cyclic catalytic shift between calls
  - Negative Control B: superposed parent query (|u_0> + |u_1>)/sqrt(2) coupled to
    maximally mixed C (I_2 / 2) via controlled unitary (V_0 = I, V_1 = X) vs
    control (V_0 = I, V_1 = I)
  - Programmable Conjugation Witness: explicit 3-qubit (dim = 8) fixed chaotic unitary
    scrambler U conjugated with distinct local boundary kicks V_1 = X_0 and V_2 = Z_0
VERIFICATION INPUTS:
  - Exhaustive Bayes-optimal decoding across all 2^(w+c) = 128 input pairs for
    adversarial/random injective parking encoders verifying P_succ <= 2^(a-w) = 0.25,
    plus exact complex Hermitian Jacobi eigensolver checks on quantum unital POVMs
  - Exact complex Hermitian Jacobi eigensolver on 16x16 density matrices verifying
    strict microstate purity drop (< 1.0) and fidelity drop (< 1.0), exact
    ||rho_t||_infty <= 2^(-c) = 0.125 (< 1e-15 tolerance), trace-norm contractivity
    at every step, and ideal-state telescoping
    ||rho_N - rho_N^ideal||_1 <= 4 * N * sqrt(2^S_stack * eps_0)
  - Exact numerical verification of 2^t reset blowup (0.125 -> 0.25 -> 0.50 -> 1.0),
    superposed-query off-diagonal coherence collapse (0.5 -> 0.0, visibility 1 -> 0),
    and programmable conjugation unitarity, I_C/2^c preservation, and non-identity
  - Automated hygiene gates: pure 7-bit ASCII across all non-.lean files, zero
    forbidden Lean tokens, AxiomAudit (69 theorems), and 3-leaf leanchecker receipt
"""

from __future__ import annotations

import cmath
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


CMat = List[List[complex]]


# ============================================================================
# 1. Exact Stdlib Complex Linear Algebra & Hermitian Jacobi Eigensolver
# ============================================================================

def mat_zero(n: int) -> CMat:
    return [[0j] * n for _ in range(n)]


def mat_eye(n: int) -> CMat:
    m = mat_zero(n)
    for i in range(n):
        m[i][i] = 1.0 + 0j
    return m


def mat_dag(a: CMat) -> CMat:
    r = len(a)
    c = len(a[0])
    return [[a[j][i].conjugate() for j in range(r)] for i in range(c)]


def mat_mul(a: CMat, b: CMat) -> CMat:
    r = len(a)
    k = len(a[0])
    c = len(b[0])
    out = mat_zero(r)
    if c != r:
        out = [[0j] * c for _ in range(r)]
    for i in range(r):
        ai = a[i]
        oi = out[i]
        for t in range(k):
            v = ai[t]
            if v != 0j:
                bt = b[t]
                for j in range(c):
                    oi[j] += v * bt[j]
    return out


def mat_add(a: CMat, b: CMat) -> CMat:
    n = len(a)
    m = len(a[0])
    return [[a[i][j] + b[i][j] for j in range(m)] for i in range(n)]


def mat_sub(a: CMat, b: CMat) -> CMat:
    n = len(a)
    m = len(a[0])
    return [[a[i][j] - b[i][j] for j in range(m)] for i in range(n)]


def mat_scale(a: CMat, alpha: complex) -> CMat:
    n = len(a)
    m = len(a[0])
    return [[alpha * a[i][j] for j in range(m)] for i in range(n)]


def mat_kron(a: CMat, b: CMat) -> CMat:
    ra, ca = len(a), len(a[0])
    rb, cb = len(b), len(b[0])
    out = [[0j] * (ca * cb) for _ in range(ra * rb)]
    for i in range(ra):
        for j in range(ca):
            aij = a[i][j]
            if aij == 0j:
                continue
            for p in range(rb):
                for q in range(cb):
                    out[i * rb + p][j * cb + q] = aij * b[p][q]
    return out


def mat_trace(a: CMat) -> complex:
    return sum((a[i][i] for i in range(len(a))), 0j)


def mat_max_abs(a: CMat) -> float:
    return max(abs(a[i][j]) for i in range(len(a)) for j in range(len(a[0])))


def mat_frob_norm(a: CMat) -> float:
    return math.sqrt(sum(abs(a[i][j]) ** 2 for i in range(len(a)) for j in range(len(a[0]))))


def conj_unitary(u: CMat, rho: CMat) -> CMat:
    return mat_mul(mat_mul(u, rho), mat_dag(u))


def hermitian_jacobi_eigvals(mat: CMat, max_sweeps: int = 80, tol: float = 1e-14) -> List[float]:
    """Compute all eigenvalues of a complex Hermitian matrix via 2n x 2n real
    symmetric block embedding [[Re A, -Im A], [Im A, Re A]] and cyclic Jacobi.
    Every eigenvalue of A appears with multiplicity 2 in the real embedding.
    """
    n = len(mat)
    m = 2 * n
    # Symmetrize Hermitian part explicitly
    h_re = [[0.5 * (mat[i][j].real + mat[j][i].real) for j in range(n)] for i in range(n)]
    h_im = [[0.5 * (mat[i][j].imag - mat[j][i].imag) for j in range(n)] for i in range(n)]
    a = [[0.0] * m for _ in range(m)]
    for i in range(n):
        for j in range(n):
            a[i][j] = h_re[i][j]
            a[i + n][j + n] = h_re[i][j]
            a[i][j + n] = -h_im[i][j]
            a[i + n][j] = h_im[i][j]

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(m):
            ap = a[p]
            for q in range(p + 1, m):
                val = abs(ap[q])
                if val > max_off:
                    max_off = val
        if max_off < tol:
            break
        for p in range(m):
            for q in range(p + 1, m):
                apq = a[p][q]
                if abs(apq) < tol * 0.1:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(m):
                    if r == p or r == q:
                        continue
                    arp = a[r][p]
                    arq = a[r][q]
                    nrp = c * arp - s * arq
                    nrq = s * arp + c * arq
                    a[r][p] = nrp
                    a[p][r] = nrp
                    a[r][q] = nrq
                    a[q][r] = nrq

    raw = sorted(a[i][i] for i in range(m))
    # Pair consecutive duplicate eigenvalues from the 2n x 2n real embedding
    eigs = [0.5 * (raw[2 * i] + raw[2 * i + 1]) for i in range(n)]
    return eigs


def hermitian_op_norm(mat: CMat) -> float:
    return max(abs(x) for x in hermitian_jacobi_eigvals(mat))


def hermitian_trace_norm(mat: CMat) -> float:
    return sum(abs(x) for x in hermitian_jacobi_eigvals(mat))


def hermitian_inv_sqrt(mat: CMat, eps: float = 1e-12) -> CMat:
    """Compute M^(-1/2) on the support of PSD Hermitian matrix M via direct
    complex Jacobi eigendecomposition (2n x 2n real symmetric embedding)."""
    n = len(mat)
    m = 2 * n
    h_re = [[0.5 * (mat[i][j].real + mat[j][i].real) for j in range(n)] for i in range(n)]
    h_im = [[0.5 * (mat[i][j].imag - mat[j][i].imag) for j in range(n)] for i in range(n)]
    a = [[0.0] * m for _ in range(m)]
    v = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
    for i in range(n):
        for j in range(n):
            a[i][j] = h_re[i][j]
            a[i + n][j + n] = h_re[i][j]
            a[i][j + n] = -h_im[i][j]
            a[i + n][j] = h_im[i][j]

    for _ in range(80):
        max_off = 0.0
        for p in range(m):
            for q in range(p + 1, m):
                val = abs(a[p][q])
                if val > max_off:
                    max_off = val
        if max_off < 1e-14:
            break
        for p in range(m):
            for q in range(p + 1, m):
                apq = a[p][q]
                if abs(apq) < 1e-15:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for r in range(m):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        a[r][p] = a[p][r] = c * arp - s * arq
                        a[r][q] = a[q][r] = s * arp + c * arq
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq

    # Build f(A) in real embedding: V * diag(f(lambda)) * V^T, then extract top-left & bottom-left
    fdiag = [1.0 / math.sqrt(a[k][k]) if a[k][k] > eps else 0.0 for k in range(m)]
    out = mat_zero(n)
    for i in range(n):
        for j in range(n):
            re_val = 0.0
            im_val = 0.0
            for k in range(m):
                fk = fdiag[k]
                if fk == 0.0:
                    continue
                re_val += v[i][k] * fk * v[j][k]
                im_val += v[i + n][k] * fk * v[j][k]
            out[i][j] = complex(re_val, im_val)
    return out


def random_unitary(n: int, rng: random.Random) -> CMat:
    """Deterministic Haar-like random unitary via Gram-Schmidt on complex Gaussians."""
    cols: List[List[complex]] = []
    for _ in range(n):
        vec = [complex(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(n)]
        for prev in cols:
            proj = sum(prev[i].conjugate() * vec[i] for i in range(n))
            vec = [vec[i] - proj * prev[i] for i in range(n)]
        norm = math.sqrt(sum(abs(x) ** 2 for x in vec))
        vec = [x / norm for x in vec]
        cols.append(vec)
    return [[cols[j][i] for j in range(n)] for i in range(n)]


# Standard 1-qubit gates
I2: CMat = [[1 + 0j, 0j], [0j, 1 + 0j]]
X2: CMat = [[0j, 1 + 0j], [1 + 0j, 0j]]
Y2: CMat = [[0j, -1j], [1j, 0j]]
Z2: CMat = [[1 + 0j, 0j], [0j, -1 + 0j]]
H2: CMat = [[1 / math.sqrt(2) + 0j, 1 / math.sqrt(2) + 0j],
            [1 / math.sqrt(2) + 0j, -1 / math.sqrt(2) + 0j]]
T2: CMat = [[1 + 0j, 0j], [0j, cmath.exp(1j * math.pi / 4.0)]]


def partial_trace_first(rho: CMat, d_a: int, d_b: int) -> CMat:
    """Compute Tr_A(rho) on H_A (dim d_a) tensor H_B (dim d_b)."""
    out = mat_zero(d_b)
    for b1 in range(d_b):
        for b2 in range(d_b):
            s = 0j
            for a in range(d_a):
                s += rho[a * d_b + b1][a * d_b + b2]
            out[b1][b2] = s
    return out


def partial_trace_second(rho: CMat, d_a: int, d_b: int) -> CMat:
    """Compute Tr_B(rho) on H_A (dim d_a) tensor H_B (dim d_b)."""
    out = mat_zero(d_a)
    for a1 in range(d_a):
        for a2 in range(d_a):
            s = 0j
            for b in range(d_b):
                s += rho[a1 * d_b + b][a2 * d_b + b]
            out[a1][a2] = s
    return out


# ============================================================================
# 2. Experiment 1: Catalytic Parking Obstruction (Classical + Quantum Unital)
# ============================================================================

def verify_catalytic_parking() -> Dict[str, object]:
    """Exhaustive finite-domain classical verification (w=4, a=2, c=3) plus
    quantum unital POVM verification (w=3, a=1, c=2)."""
    rng = random.Random(20260421)
    w, a, c = 4, 2, 3
    n_w = 1 << w   # 16
    n_a = 1 << a   # 4
    n_c = 1 << c   # 8
    total_pairs = n_w * n_c  # 128
    cap_pairs = n_a * n_c    # 32
    theoretical_max = 2.0 ** (a - w)  # 0.25

    def eval_optimal_bayes(enc: List[List[Tuple[int, int]]]) -> Tuple[int, float, bool]:
        # Verify per-x injectivity in tau
        for x in range(n_w):
            if len(set(enc[x])) != n_c:
                return 0, 0.0, False
        # Optimal Bayes decoder chooses argmax_x count(x | output y)
        buckets: Dict[Tuple[int, int], Dict[int, int]] = {}
        for x in range(n_w):
            for tau in range(n_c):
                y = enc[x][tau]
                b = buckets.setdefault(y, {})
                b[x] = b.get(x, 0) + 1
        recovered = sum(max(counts.values()) for counts in buckets.values())
        return recovered, recovered / total_pairs, True

    classical_trials = []

    # Trial 1: Faithful clean-prefix + XOR-pad into C (achieves tight bound 0.25)
    enc_xor = [[(x & (n_a - 1), tau ^ (x >> a)) for tau in range(n_c)] for x in range(n_w)]
    rec, prob, inj = eval_optimal_bayes(enc_xor)
    classical_trials.append({
        "name": "faithful_prefix_xor_pad",
        "per_x_injective": inj,
        "recovered_pairs": rec,
        "total_pairs": total_pairs,
        "recovery_prob": prob,
        "bound_2_pow_a_minus_w": theoretical_max,
        "passed": inj and rec <= cap_pairs and prob <= theoretical_max + 1e-15,
    })

    # Trial 2: Modular scrambling non-restoring map (s = (x + tau) mod 2^a, tau' = (3*tau + x) mod 2^c)
    enc_mod = [[((x + tau) % n_a, (3 * tau + x) % n_c) for tau in range(n_c)] for x in range(n_w)]
    rec, prob, inj = eval_optimal_bayes(enc_mod)
    classical_trials.append({
        "name": "modular_nonrestoring_mix",
        "per_x_injective": inj,
        "recovered_pairs": rec,
        "total_pairs": total_pairs,
        "recovery_prob": prob,
        "bound_2_pow_a_minus_w": theoretical_max,
        "passed": inj and rec <= cap_pairs and prob <= theoretical_max + 1e-15,
    })

    # Trials 3..12: 10 random adversarial per-x injective maps into {0,1}^a x {0,1}^c
    all_outputs = [(s, t) for s in range(n_a) for t in range(n_c)]
    max_rand_prob = 0.0
    max_rand_rec = 0
    all_rand_ok = True
    for _ in range(10):
        enc_rand = [rng.sample(all_outputs, n_c) for _ in range(n_w)]
        rec, prob, inj = eval_optimal_bayes(enc_rand)
        max_rand_prob = max(max_rand_prob, prob)
        max_rand_rec = max(max_rand_rec, rec)
        if not (inj and rec <= cap_pairs and prob <= theoretical_max + 1e-15):
            all_rand_ok = False
    classical_trials.append({
        "name": "10_random_adversarial_injective_encoders",
        "per_x_injective": all_rand_ok,
        "max_recovered_pairs": max_rand_rec,
        "total_pairs": total_pairs,
        "max_recovery_prob": max_rand_prob,
        "bound_2_pow_a_minus_w": theoretical_max,
        "passed": all_rand_ok,
    })

    # Quantum Unital POVM Verification: w = 3 (M=8 messages), a = 1, c = 2 (D = 2^(a+c) = 8)
    qw, qa, qc = 3, 1, 2
    q_m = 1 << qw   # 8
    q_d = 1 << (qa + qc)  # 8
    q_bound = 2.0 ** (qa - qw)  # 0.25
    # Initial state on A x C: |0><0| tensor (I_C / 2^c), op-norm = 2^(-c) = 0.25
    proj0 = [[1.0 + 0j, 0j], [0j, 0j]]
    rho0_q = mat_kron(proj0, mat_scale(mat_eye(1 << qc), 1.0 / (1 << qc)))

    # Build M = 8 parked states rho_x via irreversible unital mixtures of 3 random unitaries
    # (ZERO microstate restoration!)
    rhos_q: List[CMat] = []
    max_opnorm_q = 0.0
    for _ in range(q_m):
        weights = [0.5, 0.3, 0.2]
        rho_x = mat_zero(q_d)
        for wt in weights:
            u = random_unitary(q_d, rng)
            rho_x = mat_add(rho_x, mat_scale(conj_unitary(u, rho0_q), wt))
        max_opnorm_q = max(max_opnorm_q, hermitian_op_norm(rho_x))
        rhos_q.append(rho_x)

    # Pretty Good Measurement (PGM) POVM: M_x = S^(-1/2) rho_x S^(-1/2), S = sum_x rho_x
    sum_rho = mat_zero(q_d)
    for rx in rhos_q:
        sum_rho = mat_add(sum_rho, rx)
    s_inv_sqrt = hermitian_inv_sqrt(sum_rho)
    pgm_povm = [mat_mul(mat_mul(s_inv_sqrt, rx), s_inv_sqrt) for rx in rhos_q]
    povm_sum = mat_zero(q_d)
    for mx in pgm_povm:
        povm_sum = mat_add(povm_sum, mx)
    povm_completeness_err = mat_max_abs(mat_sub(povm_sum, mat_eye(q_d)))
    pgm_min_eig = min(min(hermitian_jacobi_eigvals(mx)) for mx in pgm_povm)

    pgm_trace_sum = sum(mat_trace(mat_mul(pgm_povm[x], rhos_q[x])).real for x in range(q_m))
    pgm_avg_prob = pgm_trace_sum / q_m
    scaled_trace_sum = (1 << qc) * pgm_trace_sum  # <= Tr(I_D) = q_d = 8

    # Also test a random projective/POVM basis measurement
    u_meas = random_unitary(q_d, rng)
    proj_povm: List[CMat] = []
    for x in range(q_m):
        col = [u_meas[i][x] for i in range(q_d)]
        mx = [[col[i] * col[j].conjugate() for j in range(q_d)] for i in range(q_d)]
        proj_povm.append(mx)
    proj_trace_sum = sum(mat_trace(mat_mul(proj_povm[x], rhos_q[x])).real for x in range(q_m))
    proj_avg_prob = proj_trace_sum / q_m

    quantum_passed = (
        max_opnorm_q <= (1.0 / (1 << qc)) + 1e-13
        and povm_completeness_err < 1e-12
        and pgm_min_eig > -1e-12
        and scaled_trace_sum <= q_d + 1e-12
        and pgm_avg_prob <= q_bound + 1e-12
        and proj_avg_prob <= q_bound + 1e-12
    )

    return {
        "classical_params": {"w": w, "a": a, "c": c, "bound_2_pow_a_minus_w": theoretical_max},
        "classical_trials": classical_trials,
        "quantum_params": {
            "w": qw,
            "a": qa,
            "c": qc,
            "dim_D": q_d,
            "max_state_opnorm": max_opnorm_q,
            "expected_opnorm_ceiling": 1.0 / (1 << qc),
            "pgm_povm_completeness_err": povm_completeness_err,
            "pgm_povm_min_eig": pgm_min_eig,
            "pgm_scaled_trace_sum": scaled_trace_sum,
            "tr_I_D_ceiling": q_d,
            "pgm_avg_recovery_prob": pgm_avg_prob,
            "random_basis_avg_recovery_prob": proj_avg_prob,
            "bound_2_pow_a_minus_w": q_bound,
            "passed": quantum_passed,
        },
        "all_passed": all(t["passed"] for t in classical_trials) and quantum_passed,
    }


# ============================================================================
# 3. Experiment 2: Unital Thermal-Channel Entropic DQC (ZERO Restoration!)
# ============================================================================

def verify_unital_thermal_dqc() -> Dict[str, object]:
    """3-step classical-query recursion (S_stack=1, C=3, dim=16, |Bad|=1, eps_0=0.125)
    under an irreversible random-Pauli / depolarizing thermal scrambling channel
    Phi_u(I_C) = I_C with ZERO U^dagger microstate restoration."""
    rng = random.Random(20261121)
    s_stack = 1
    c_bits = 3
    dim_s = 1 << s_stack  # 2
    dim_c = 1 << c_bits   # 8
    dim = dim_s * dim_c   # 16
    bad_tau = 7           # |Bad| = 1 out of 8 => eps_0 = 0.125
    eps_0 = 1.0 / dim_c   # 0.125
    opnorm_ceiling = 1.0 / dim_c  # 0.125

    # Build 4 distinct 3-qubit Pauli / scrambling unitaries on C for the irreversible
    # thermal channel Phi_thermal(sigma) = sum_k p_k K_k sigma K_k^dagger
    p_weights = [0.40, 0.25, 0.20, 0.15]
    k_ops_c: List[CMat] = [
        mat_kron(mat_kron(I2, I2), I2),
        mat_kron(mat_kron(X2, Z2), I2),
        mat_kron(mat_kron(Y2, I2), X2),
        mat_kron(mat_kron(Z2, X2), Y2),
    ]
    k_ops_full: List[CMat] = [mat_kron(mat_eye(dim_s), kc) for kc in k_ops_c]

    def apply_thermal_on_c(sigma_c: CMat) -> CMat:
        out = mat_zero(dim_c)
        for wt, kc in zip(p_weights, k_ops_c):
            out = mat_add(out, mat_scale(conj_unitary(kc, sigma_c), wt))
        return out

    def apply_thermal_full(rho: CMat) -> CMat:
        out = mat_zero(dim)
        for wt, kf in zip(p_weights, k_ops_full):
            out = mat_add(out, mat_scale(conj_unitary(kf, rho), wt))
        return out

    # Verify strict unitality Phi_thermal(I_C / 2^c) = I_C / 2^c
    ic_mixed = mat_scale(mat_eye(dim_c), 1.0 / dim_c)
    unital_err = mat_max_abs(mat_sub(apply_thermal_on_c(ic_mixed), ic_mixed))

    # Verify GENUINE IRREVERSIBILITY (ZERO microstate restoration tau -> tau!) on |0><0| in C
    pure_tau0 = mat_zero(dim_c)
    pure_tau0[0][0] = 1.0 + 0j
    scrambled_tau0 = apply_thermal_on_c(pure_tau0)
    microstate_fidelity = scrambled_tau0[0][0].real  # = 0.40 < 1.0!
    microstate_purity = mat_trace(mat_mul(scrambled_tau0, scrambled_tau0)).real  # = 0.285 < 1.0!

    # Build controlled bad-tau perturbation unitary on S_stack x C:
    # Acts as I on tau != bad_tau, and applies a small/full unitary error X on S_stack when tau == bad_tau
    u_bad_err = mat_eye(dim)
    idx0 = 0 * dim_c + bad_tau
    idx1 = 1 * dim_c + bad_tau
    u_bad_err[idx0][idx0] = 0j
    u_bad_err[idx1][idx1] = 0j
    u_bad_err[idx0][idx1] = 1.0 + 0j
    u_bad_err[idx1][idx0] = 1.0 + 0j

    # Initial state rho_0 = |0><0| tensor (I_C / 8)
    proj0_s = [[1.0 + 0j, 0j], [0j, 0j]]
    rho_ideal = mat_kron(proj0_s, ic_mixed)
    rho_actual = [row[:] for row in rho_ideal]

    step_records = []
    cumulative_ideal_step_err = 0.0
    max_opnorm_violation = 0.0
    all_contractive = True
    all_telescoping_ok = True

    # Step 0 check
    op0_ideal = hermitian_op_norm(rho_ideal)
    op0_actual = hermitian_op_norm(rho_actual)
    step_records.append({
        "step": 0,
        "opnorm_ideal": op0_ideal,
        "opnorm_actual": op0_actual,
        "opnorm_ceiling": opnorm_ceiling,
        "trace_dist_actual_vs_ideal": 0.0,
        "master_bound_4N_sqrt": 0.0,
        "contractive": True,
    })

    for step in range(1, 4):
        # Classical parent query unitary on S_stack x C
        u_parent = random_unitary(dim, rng)

        # Ideal evolution: parent unitary -> irreversible unital thermal scrambler
        rho_ideal_pre = conj_unitary(u_parent, rho_ideal)
        rho_ideal_next = apply_thermal_full(rho_ideal_pre)

        # Actual evolution on rho_{t-1}^{ideal} (for exact 1-step ideal error)
        rho_actual_from_ideal = apply_thermal_full(
            conj_unitary(u_bad_err, conj_unitary(u_parent, rho_ideal))
        )
        one_step_ideal_err = hermitian_trace_norm(
            mat_sub(rho_actual_from_ideal, rho_ideal_next)
        )
        cumulative_ideal_step_err += one_step_ideal_err

        # Actual evolution on rho_{t-1}^{actual}
        rho_actual_pre = conj_unitary(u_bad_err, conj_unitary(u_parent, rho_actual))
        dist_before_thermal = hermitian_trace_norm(
            mat_sub(rho_actual_pre, conj_unitary(u_bad_err, rho_ideal_pre))
        )
        rho_actual_next = apply_thermal_full(rho_actual_pre)
        dist_after_thermal = hermitian_trace_norm(
            mat_sub(rho_actual_next, rho_actual_from_ideal)
        )

        # Verify trace-distance contractivity of the irreversible unital thermal channel
        dist_prev = hermitian_trace_norm(mat_sub(rho_actual, rho_ideal))
        contractive = (
            dist_after_thermal <= dist_before_thermal + 1e-13
            and dist_after_thermal <= dist_prev + 1e-13
        )
        if not contractive:
            all_contractive = False

        rho_ideal = rho_ideal_next
        rho_actual = rho_actual_next

        op_ideal = hermitian_op_norm(rho_ideal)
        op_actual = hermitian_op_norm(rho_actual)
        max_opnorm_violation = max(
            max_opnorm_violation,
            max(0.0, op_ideal - opnorm_ceiling),
            max(0.0, op_actual - opnorm_ceiling),
        )
        dist_curr = hermitian_trace_norm(mat_sub(rho_actual, rho_ideal))
        master_bound = 4.0 * step * math.sqrt(dim_s * eps_0)
        tele_ok = (
            dist_curr <= cumulative_ideal_step_err + 1e-12
            and dist_curr <= master_bound + 1e-12
        )
        if not tele_ok:
            all_telescoping_ok = False

        step_records.append({
            "step": step,
            "opnorm_ideal": op_ideal,
            "opnorm_actual": op_actual,
            "opnorm_ceiling": opnorm_ceiling,
            "dist_before_thermal": dist_before_thermal,
            "dist_after_thermal": dist_after_thermal,
            "contractive": contractive,
            "one_step_ideal_err": one_step_ideal_err,
            "cumulative_ideal_step_err": cumulative_ideal_step_err,
            "trace_dist_actual_vs_ideal": dist_curr,
            "master_bound_4N_sqrt": master_bound,
            "telescoping_ok": tele_ok,
        })

    passed = (
        unital_err < 1e-15
        and microstate_fidelity < 0.5
        and microstate_purity < 0.5
        and max_opnorm_violation < 1e-14
        and all_contractive
        and all_telescoping_ok
    )

    return {
        "params": {
            "S_stack": s_stack,
            "C_qubits": c_bits,
            "dim": dim,
            "num_bad_tau": 1,
            "eps_0": eps_0,
            "opnorm_ceiling": opnorm_ceiling,
        },
        "thermal_channel_unital_err": unital_err,
        "microstate_restoration_absent": {
            "pure_tau0_fidelity_after_Phi": microstate_fidelity,
            "pure_tau0_purity_after_Phi": microstate_purity,
            "strictly_irreversible": microstate_fidelity < 1.0 and microstate_purity < 1.0,
        },
        "max_opnorm_violation": max_opnorm_violation,
        "all_steps_contractive": all_contractive,
        "all_steps_telescoping_ok": all_telescoping_ok,
        "steps": step_records,
        "passed": passed,
    }


# ============================================================================
# 4. Experiment 3: Both Negative Controls (Reset Blowup + Superposed Decoherence)
# ============================================================================

def verify_negative_controls() -> Dict[str, object]:
    # Negative Control A: q = 1 qubit reset over t = 0, 1, 2, 3 calls on c = 3 (dim = 8)
    # Between calls, a cyclic 3-qubit permutation shifts qubit 1 -> 0, 2 -> 1, 0 -> 2
    # so each call resets a fresh catalytic qubit!
    c_bits = 3
    dim = 1 << c_bits  # 8
    rho = mat_scale(mat_eye(dim), 1.0 / dim)

    # Cyclic left shift on 3 qubits: (b0, b1, b2) -> (b1, b2, b0)
    u_shift = mat_zero(dim)
    for x in range(dim):
        b0 = (x >> 2) & 1
        b1 = (x >> 1) & 1
        b2 = x & 1
        y = (b1 << 2) | (b2 << 1) | b0
        u_shift[y][x] = 1.0 + 0j

    proj0 = [[1.0 + 0j, 0j], [0j, 0j]]
    reset_trajectory = []
    expected_norms = [0.125, 0.25, 0.5, 1.0]
    reset_ok = True
    for t in range(4):
        op = hermitian_op_norm(rho)
        tr = mat_trace(rho).real
        err = abs(op - expected_norms[t])
        if err > 1e-14 or abs(tr - 1.0) > 1e-14:
            reset_ok = False
        reset_trajectory.append({
            "call_t": t,
            "opnorm": op,
            "expected_2_pow_t_minus_c": expected_norms[t],
            "abs_err": err,
            "trace": tr,
        })
        if t < 3:
            # Trace-preserving 1-qubit reset on qubit 0: |0><0| tensor Tr_0(rho)
            tr_rest = partial_trace_first(rho, 2, 4)
            rho_reset = mat_kron(proj0, tr_rest)
            # Rotate qubits so next call resets the next catalytic qubit
            rho = conj_unitary(u_shift, rho_reset)

    # Negative Control B: Superposed parent query (|0> + |1>)/sqrt(2) on U x C (2 x 2)
    plus_proj = [[0.5 + 0j, 0.5 + 0j], [0.5 + 0j, 0.5 + 0j]]
    ic2 = [[0.5 + 0j, 0j], [0j, 0.5 + 0j]]
    rho0_uc = mat_kron(plus_proj, ic2)

    def build_controlled_kick(v0: CMat, v1: CMat) -> CMat:
        p0 = [[1.0 + 0j, 0j], [0j, 0j]]
        p1 = [[0j, 0j], [0j, 1.0 + 0j]]
        return mat_add(mat_kron(p0, v0), mat_kron(p1, v1))

    w_diff = build_controlled_kick(I2, X2)
    w_same = build_controlled_kick(I2, I2)

    rho_diff_red = partial_trace_second(conj_unitary(w_diff, rho0_uc), 2, 2)
    rho_same_red = partial_trace_second(conj_unitary(w_same, rho0_uc), 2, 2)

    coh_init = abs(plus_proj[0][1])
    coh_diff = abs(rho_diff_red[0][1])
    coh_same = abs(rho_same_red[0][1])
    vis_init = 2.0 * coh_init
    vis_diff = 2.0 * coh_diff
    vis_same = 2.0 * coh_same

    decoherence_ok = (
        abs(coh_init - 0.5) < 1e-15
        and coh_diff < 1e-15
        and abs(coh_same - 0.5) < 1e-15
        and abs(vis_diff - 0.0) < 1e-15
        and abs(vis_same - 1.0) < 1e-15
    )

    return {
        "negative_control_reset_blowup": {
            "q": 1,
            "c": 3,
            "trajectory": reset_trajectory,
            "exact_2_pow_t_blowup": reset_ok,
        },
        "negative_control_superposed_decoherence": {
            "initial_offdiag_coherence": coh_init,
            "initial_visibility": vis_init,
            "v0_I_v1_X_offdiag_coherence": coh_diff,
            "v0_I_v1_X_visibility": vis_diff,
            "v0_I_v1_I_offdiag_coherence": coh_same,
            "v0_I_v1_I_visibility": vis_same,
            "visibility_collapse_verified": decoherence_ok,
        },
        "all_passed": reset_ok and decoherence_ok,
    }


# ============================================================================
# 5. Experiment 4: Programmable Conjugation Witness (3-Qubit Scrambler)
# ============================================================================

def verify_programmable_conjugation() -> Dict[str, object]:
    """Explicit 3-qubit (dim = 8) fixed chaotic unitary scrambler U conjugated with
    two distinct single-qubit boundary kicks V_1 = X_0, V_2 = Z_0 (and V_id = I)."""
    dim = 8
    # Build deterministic non-Clifford 3-qubit chaotic scrambler U:
    # Layer 1: (H tensor T tensor H)
    layer1 = mat_kron(mat_kron(H2, T2), H2)
    # Layer 2: CNOT(0->1) on qubits 0,1 tensor I, then CZ(1,2)
    cnot01_2q = [
        [1 + 0j, 0j, 0j, 0j],
        [0j, 1 + 0j, 0j, 0j],
        [0j, 0j, 0j, 1 + 0j],
        [0j, 0j, 1 + 0j, 0j],
    ]
    layer2 = mat_kron(cnot01_2q, I2)
    cz12_2q = [
        [1 + 0j, 0j, 0j, 0j],
        [0j, 1 + 0j, 0j, 0j],
        [0j, 0j, 1 + 0j, 0j],
        [0j, 0j, 0j, -1 + 0j],
    ]
    layer3 = mat_kron(I2, cz12_2q)
    layer4 = mat_kron(mat_kron(T2, H2), T2)
    u_scram = mat_mul(layer4, mat_mul(layer3, mat_mul(layer2, layer1)))
    u_dag = mat_dag(u_scram)

    eye8 = mat_eye(dim)
    ic8 = mat_scale(eye8, 1.0 / dim)
    u_unitarity_err = mat_max_abs(mat_sub(mat_mul(u_dag, u_scram), eye8))

    v1 = mat_kron(mat_kron(X2, I2), I2)
    v2 = mat_kron(mat_kron(Z2, I2), I2)

    w1 = mat_mul(u_dag, mat_mul(v1, u_scram))
    w2 = mat_mul(u_dag, mat_mul(v2, u_scram))
    w_id = mat_mul(u_dag, mat_mul(eye8, u_scram))

    w1_unit_err = mat_max_abs(mat_sub(mat_mul(mat_dag(w1), w1), eye8))
    w2_unit_err = mat_max_abs(mat_sub(mat_mul(mat_dag(w2), w2), eye8))
    w1_ic_err = mat_max_abs(mat_sub(conj_unitary(w1, ic8), ic8))
    w2_ic_err = mat_max_abs(mat_sub(conj_unitary(w2, ic8), ic8))

    w1_dist_id = mat_frob_norm(mat_sub(w1, eye8))
    w2_dist_id = mat_frob_norm(mat_sub(w2, eye8))
    w1_w2_dist = mat_frob_norm(mat_sub(w1, w2))
    wid_dist_id = mat_frob_norm(mat_sub(w_id, eye8))

    passed = (
        u_unitarity_err < 1e-14
        and w1_unit_err < 1e-14
        and w2_unit_err < 1e-14
        and w1_ic_err < 1e-15
        and w2_ic_err < 1e-15
        and wid_dist_id < 1e-14
        and w1_dist_id > 3.9
        and w2_dist_id > 3.9
        and w1_w2_dist > 3.9
    )

    return {
        "qubits": 3,
        "dim": dim,
        "scrambler_unitarity_err": u_unitarity_err,
        "w1_unitarity_err": w1_unit_err,
        "w2_unitarity_err": w2_unit_err,
        "w1_preserves_I_C_err": w1_ic_err,
        "w2_preserves_I_C_err": w2_ic_err,
        "w_id_dist_from_I": wid_dist_id,
        "w1_frob_dist_from_I": w1_dist_id,
        "w2_frob_dist_from_I": w2_dist_id,
        "w1_w2_frob_dist": w1_w2_dist,
        "breaks_gjw_identity_trap": passed,
        "passed": passed,
    }


# ============================================================================
# 6. Automated Hygiene Gate (ASCII, Lean Purity, AxiomAudit, Leanchecker)
# ============================================================================

def verify_hygiene_gates(stage_dir: Path) -> Dict[str, object]:
    non_ascii_violations: List[str] = []
    forbidden_lean_hits: List[str] = []

    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(stage_dir)
        if ".lake" in rel.parts or "__pycache__" in rel.parts:
            continue
        raw = p.read_bytes()
        if p.suffix != ".lean":
            bad_bytes = [b for b in raw if b >= 128]
            if bad_bytes:
                non_ascii_violations.append(f"{rel}: {len(bad_bytes)} non-ASCII bytes")
        else:
            text = raw.decode("utf-8", errors="replace")
            # Strip comments before checking forbidden tokens
            stripped = re.sub(r"/-.*?-/", "", text, flags=re.S)
            stripped = re.sub(r"--[^\n]*", "", stripped)
            for tok in ("sorry", "admit", "native_decide", "axiom ", "unsafe ", "implemented_by"):
                if re.search(r"\b" + re.escape(tok.strip()) + r"\b", stripped):
                    forbidden_lean_hits.append(f"{rel}: contains '{tok.strip()}'")

    # Parse AxiomAudit output
    axiom_path = stage_dir / "lean_proofs" / "axiom_audit_output.txt"
    axiom_theorems = 0
    bad_axioms: List[str] = []
    allowed_axioms = {"propext", "Classical.choice", "Quot.sound"}
    if axiom_path.exists():
        for line in axiom_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m_no = re.search(r"'([^']+)' does not depend on any axioms", line)
            m_yes = re.search(r"'([^']+)' depends on axioms: \[([^\]]*)\]", line)
            if m_no:
                axiom_theorems += 1
            elif m_yes:
                axiom_theorems += 1
                thm = m_yes.group(1)
                axs = [a.strip() for a in m_yes.group(2).split(",") if a.strip()]
                for ax in axs:
                    if ax not in allowed_axioms:
                        bad_axioms.append(f"{thm}: {ax}")
    else:
        bad_axioms.append("axiom_audit_output.txt missing")

    # Parse leanchecker receipt
    lc_path = stage_dir / "lean_proofs" / "leanchecker_receipt.txt"
    expected_leaves = [
        "Wall2N21.HyperbolaObstructions",
        "Wall2N21.UnitalThermalDQC",
        "AxiomAudit",
    ]
    lc_leaves_ok: Dict[str, bool] = {m: False for m in expected_leaves}
    lc_banner_ok = False
    if lc_path.exists():
        lc_text = lc_path.read_text(encoding="utf-8", errors="replace")
        lc_banner_ok = "ALL 3 LEAF MODULES PASSED LEANCHECKER!" in lc_text
        blocks = lc_text.split("=== leanchecker --verbose ")
        for blk in blocks[1:]:
            first_line = blk.splitlines()[0].replace(" ===", "").strip()
            if first_line in lc_leaves_ok:
                if f"replaying {first_line}" in blk and "EXIT_CODE=0" in blk:
                    lc_leaves_ok[first_line] = True

    passed = (
        len(non_ascii_violations) == 0
        and len(forbidden_lean_hits) == 0
        and axiom_theorems == 69
        and len(bad_axioms) == 0
        and lc_banner_ok
        and all(lc_leaves_ok.values())
    )

    return {
        "non_ascii_violations": non_ascii_violations,
        "forbidden_lean_hits": forbidden_lean_hits,
        "axiom_audit_theorem_count": axiom_theorems,
        "expected_theorem_count": 69,
        "bad_axioms": bad_axioms,
        "leanchecker_leaves_ok": lc_leaves_ok,
        "leanchecker_banner_ok": lc_banner_ok,
        "passed": passed,
    }


# ============================================================================
# 7. Main Driver
# ============================================================================

def main() -> int:
    t0 = time.perf_counter()
    stage_dir = Path(__file__).resolve().parent

    parking_res = verify_catalytic_parking()
    thermal_res = verify_unital_thermal_dqc()
    neg_res = verify_negative_controls()
    conj_res = verify_programmable_conjugation()
    hygiene_res = verify_hygiene_gates(stage_dir)

    elapsed = time.perf_counter() - t0
    all_ok = (
        bool(parking_res["all_passed"])
        and bool(thermal_res["passed"])
        and bool(neg_res["all_passed"])
        and bool(conj_res["passed"])
        and bool(hygiene_res["passed"])
        and elapsed < 10.0
    )

    evidence = {
        "stage": "N21",
        "frame": "bridge",
        "carrier": "catalytic_tape",
        "runtime_seconds": round(elapsed, 4),
        "all_checks_passed": all_ok,
        "exp1_catalytic_parking": parking_res,
        "exp2_unital_thermal_dqc": thermal_res,
        "exp3_negative_controls": neg_res,
        "exp4_programmable_conjugation": conj_res,
        "exp5_hygiene_gates": hygiene_res,
    }

    out_path = stage_dir / "evidence_n21_dqc1_and_hyperbola.json"
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    print(f"[N21] Runtime: {elapsed:.4f}s")
    print(f"[N21] Exp 1 (Catalytic Parking Classical + Quantum POVM): "
          f"{'PASS' if parking_res['all_passed'] else 'FAIL'}")
    print(f"[N21] Exp 2 (Unital Thermal DQC, ZERO Restoration):       "
          f"{'PASS' if thermal_res['passed'] else 'FAIL'}")
    print(f"[N21] Exp 3 (Reset Blowup + Superposed Decoherence):      "
          f"{'PASS' if neg_res['all_passed'] else 'FAIL'}")
    print(f"[N21] Exp 4 (Programmable Conjugation 3-Qubit Witness):   "
          f"{'PASS' if conj_res['passed'] else 'FAIL'}")
    print(f"[N21] Exp 5 (ASCII + Lean Purity + AxiomAudit + LC):      "
          f"{'PASS' if hygiene_res['passed'] else 'FAIL'}")
    print(f"[N21] OVERALL: {'ALL CHECKS PASSED' if all_ok else 'FAILED'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
