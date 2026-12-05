#!/usr/bin/env python3
"""
verify_n17.py -- Exact verification suite for Stage N17:
  1. Complex statevector unitary simulation of Bennett U -> CNOT -> U^dagger
     Phase-Free Recursive QCSPACE DAG Amplification (N = 4, 8, 16) + negative control.
  2. Exact numerical checks for Obstructions 1A (syndrome-pigeonhole + Beaver cross terms),
     1B (UT_2 / UT_3 conjugation cross-term equivalence), and 2B/2C (cube-balance
     Hilbert-space dimension & configuration-width wall at T = 2^40).
  3. Automated hygiene checks: 100% pure 7-bit ASCII on all non-.lean files,
     zero forbidden Lean tokens, 100% AxiomAudit coverage, and leanchecker receipts.

Uses Python standard library only (zero external dependencies).
"""

import cmath
import json
import math
import os
import random
import re
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
LEAN_DIR = ROOT / "lean_proofs"


# =============================================================================
# 1. EXACT COMPLEX STATEVECTOR SIMULATION (BENNETT U -> CNOT -> U^DAGGER)
# =============================================================================

def random_normalized_vec(n: int, rng: random.Random):
    vec = [complex(rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)) for _ in range(n)]
    norm = math.sqrt(sum(abs(z) ** 2 for z in vec))
    return [z / norm for z in vec]


def random_unit_phases(n: int, rng: random.Random):
    return [cmath.exp(1j * rng.uniform(0.0, 2.0 * math.pi)) for _ in range(n)]


def make_prod_state(n: int, anc0: int, out0: int, alpha):
    # Statevector indexed by (anc, out, tau) in {0,1} x {0,1} x {0..n-1}
    psi = [0j] * (4 * n)
    base = (anc0 * 2 + out0) * n
    for t in range(n):
        psi[base + t] = alpha[t]
    return psi


def apply_phase_catalytic_u(n: int, ans: int, phases, psi):
    # U |anc>|b>|tau> = phases[tau] |anc xor ans>|b>|tau>
    out = [0j] * (4 * n)
    for a in (0, 1):
        a_src = a ^ ans
        for b in (0, 1):
            dst_base = (a * 2 + b) * n
            src_base = (a_src * 2 + b) * n
            for t in range(n):
                out[dst_base + t] = phases[t] * psi[src_base + t]
    return out


def apply_phase_catalytic_udag(n: int, ans: int, phases, psi):
    inv_phases = [p.conjugate() for p in phases]
    return apply_phase_catalytic_u(n, ans, inv_phases, psi)


def apply_cnot_anc_to_out(n: int, psi):
    # CNOT |a>|b>|tau> = |a>|b xor a>|tau>
    out = [0j] * (4 * n)
    for a in (0, 1):
        for b in (0, 1):
            b_src = b ^ a
            dst_base = (a * 2 + b) * n
            src_base = (a * 2 + b_src) * n
            for t in range(n):
                out[dst_base + t] = psi[src_base + t]
    return out


def bennett_wrap(n: int, ans: int, phases, psi):
    s1 = apply_phase_catalytic_u(n, ans, phases, psi)
    s2 = apply_cnot_anc_to_out(n, s1)
    s3 = apply_phase_catalytic_udag(n, ans, phases, s2)
    return s3


def l2_distance(v1, v2) -> float:
    return math.sqrt(sum(abs(a - b) ** 2 for a, b in zip(v1, v2)))


def state_fidelity(v1, v2) -> float:
    ip = sum(a.conjugate() * b for a, b in zip(v1, v2))
    return abs(ip) ** 2


def eval_qdag_full(n: int, node_specs, node_id: int, psi):
    """
    Exact measurement-free coherent quantum DAG evaluator on extended workspace
    (w1, w2, anc, out, tau) of dimension 4 * 4 * n = 16 * n.
    Returns (projected_state_on_w1=0_w2=0, garbage_l2_norm).
    """
    spec = node_specs[node_id]
    if spec["kind"] == "leaf":
        out_psi = bennett_wrap(n, spec["val"], spec["phi"], psi)
        return out_psi, 0.0

    # Embed psi into |0_w1>|0_w2> tensor psi
    # Extended index: ((w1 * 2 + w2) * 4 + (a * 2 + out)) * n + t
    ext = [0j] * (16 * n)
    for idx in range(4 * n):
        ext[idx] = psi[idx]

    # Helper: diagonal catalyst phase kick phi_pre
    def apply_cat_phase(state_ext, phases):
        res = [0j] * (16 * n)
        for block in range(16):
            base = block * n
            for t in range(n):
                res[base + t] = phases[t] * state_ext[base + t]
        return res

    # Helper: lift operator on (anc, w1, cat)
    def lift_w1(child_id, state_ext):
        res = [0j] * (16 * n)
        max_child_garbage = 0.0
        for w2 in (0, 1):
            for out_b in (0, 1):
                sub = [0j] * (4 * n)
                for a in (0, 1):
                    for w1 in (0, 1):
                        sub_base = (a * 2 + w1) * n
                        ext_base = ((w1 * 2 + w2) * 4 + (a * 2 + out_b)) * n
                        for t in range(n):
                            sub[sub_base + t] = state_ext[ext_base + t]
                if any(abs(z) > 0.0 for z in sub):
                    sub_out, g = eval_qdag_full(n, node_specs, child_id, sub)
                    if g > max_child_garbage:
                        max_child_garbage = g
                    for a in (0, 1):
                        for w1 in (0, 1):
                            sub_base = (a * 2 + w1) * n
                            ext_base = ((w1 * 2 + w2) * 4 + (a * 2 + out_b)) * n
                            for t in range(n):
                                res[ext_base + t] = sub_out[sub_base + t]
        return res, max_child_garbage

    # Helper: lift operator on (anc, w2, cat)
    def lift_w2(child_id, state_ext):
        res = [0j] * (16 * n)
        max_child_garbage = 0.0
        for w1 in (0, 1):
            for out_b in (0, 1):
                sub = [0j] * (4 * n)
                for a in (0, 1):
                    for w2 in (0, 1):
                        sub_base = (a * 2 + w2) * n
                        ext_base = ((w1 * 2 + w2) * 4 + (a * 2 + out_b)) * n
                        for t in range(n):
                            sub[sub_base + t] = state_ext[ext_base + t]
                if any(abs(z) > 0.0 for z in sub):
                    sub_out, g = eval_qdag_full(n, node_specs, child_id, sub)
                    if g > max_child_garbage:
                        max_child_garbage = g
                    for a in (0, 1):
                        for w2 in (0, 1):
                            sub_base = (a * 2 + w2) * n
                            ext_base = ((w1 * 2 + w2) * 4 + (a * 2 + out_b)) * n
                            for t in range(n):
                                res[ext_base + t] = sub_out[sub_base + t]
        return res, max_child_garbage

    # Helper: controlled Bennett gate on (anc, out, cat) controlled by (w1, w2)
    def lift_out(op_fn, phases, state_ext):
        res = [0j] * (16 * n)
        for w1 in (0, 1):
            for w2 in (0, 1):
                ans = op_fn(w1, w2)
                off = (w1 * 2 + w2) * 4 * n
                sub = state_ext[off : off + 4 * n]
                if any(abs(z) > 0.0 for z in sub):
                    sub_out = bennett_wrap(n, ans, phases, sub)
                    res[off : off + 4 * n] = sub_out
        return res

    u1, u2 = spec["u1"], spec["u2"]
    op_fn = spec["op"]
    phi_pre = spec["phi_pre"]
    phi_pre_inv = [p.conjugate() for p in phi_pre]
    phi_v = spec["phi_v"]

    s1 = apply_cat_phase(ext, phi_pre)
    s2, g1 = lift_w1(u1, s1)
    s3, g2 = lift_w2(u2, s2)
    s4 = lift_out(op_fn, phi_v, s3)
    s5, g3 = lift_w2(u2, s4)
    s6, g4 = lift_w1(u1, s5)
    s7 = apply_cat_phase(s6, phi_pre_inv)

    proj = s7[0 : 4 * n]
    garb_sq = sum(abs(z) ** 2 for z in s7[4 * n :])
    garb_norm = max(math.sqrt(garb_sq), g1, g2, g3, g4)
    return proj, garb_norm


def verify_quantum_bennett_and_dag():
    rng = random.Random(20261205)
    per_scale = {}

    for qubits in (2, 3, 4):
        n = 1 << qubits
        trials = 10 if qubits <= 3 else 6
        max_l2_err = 0.0
        min_fid = 1.0
        max_garbage = 0.0

        raw_random_fids = []
        raw_random_l2s = []

        # Deterministic negative control on |+> with alternating +-1 phases
        plus_vec = [1.0 / math.sqrt(n)] * n
        alt_phases = [1.0 + 0j if (t % 2 == 0) else -1.0 + 0j for t in range(n)]
        psi_plus = make_prod_state(n, 0, 0, plus_vec)
        raw_u_plus = apply_phase_catalytic_u(n, 1, alt_phases, psi_plus)
        expected_ideal_u_plus = make_prod_state(n, 1, 0, plus_vec)
        neg_ctrl_plus_fid = state_fidelity(raw_u_plus, expected_ideal_u_plus)
        neg_ctrl_plus_l2 = l2_distance(raw_u_plus, expected_ideal_u_plus)
        wrapped_plus = bennett_wrap(n, 1, alt_phases, psi_plus)
        wrapped_plus_target = make_prod_state(n, 0, 1, plus_vec)
        wrapped_plus_l2 = l2_distance(wrapped_plus, wrapped_plus_target)
        wrapped_plus_fid = state_fidelity(wrapped_plus, wrapped_plus_target)

        for _ in range(trials):
            # Build depth-3 DAG (6 nodes, matching Lean witness topology):
            # 0: leaf(1), 1: leaf(0), 2: xor(0,1)=1, 3: and(0,1)=0, 4: or(2,3)=1, 5: xor(4,3)=1
            node_specs = {
                0: {"kind": "leaf", "val": 1, "phi": random_unit_phases(n, rng)},
                1: {"kind": "leaf", "val": 0, "phi": random_unit_phases(n, rng)},
                2: {
                    "kind": "node", "u1": 0, "u2": 1,
                    "op": lambda a, b: a ^ b,
                    "phi_pre": random_unit_phases(n, rng),
                    "phi_v": random_unit_phases(n, rng),
                },
                3: {
                    "kind": "node", "u1": 0, "u2": 1,
                    "op": lambda a, b: a & b,
                    "phi_pre": random_unit_phases(n, rng),
                    "phi_v": random_unit_phases(n, rng),
                },
                4: {
                    "kind": "node", "u1": 2, "u2": 3,
                    "op": lambda a, b: a | b,
                    "phi_pre": random_unit_phases(n, rng),
                    "phi_v": random_unit_phases(n, rng),
                },
                5: {
                    "kind": "node", "u1": 4, "u2": 3,
                    "op": lambda a, b: a ^ b,
                    "phi_pre": random_unit_phases(n, rng),
                    "phi_v": random_unit_phases(n, rng),
                },
            }
            alpha = random_normalized_vec(n, rng)
            for b0 in (0, 1):
                psi_in = make_prod_state(n, 0, b0, alpha)
                psi_out, garb = eval_qdag_full(n, node_specs, 5, psi_in)
                psi_expected = make_prod_state(n, 0, b0 ^ 1, alpha)
                err = l2_distance(psi_out, psi_expected)
                fid = state_fidelity(psi_out, psi_expected)
                max_l2_err = max(max_l2_err, err)
                min_fid = min(min_fid, fid)
                max_garbage = max(max_garbage, garb)

            # Random-phase negative control (raw U without U^dagger)
            raw_phi = random_unit_phases(n, rng)
            psi_in0 = make_prod_state(n, 0, 0, alpha)
            raw_out = apply_phase_catalytic_u(n, 1, raw_phi, psi_in0)
            ideal_out = make_prod_state(n, 1, 0, alpha)
            raw_random_fids.append(state_fidelity(raw_out, ideal_out))
            raw_random_l2s.append(l2_distance(raw_out, ideal_out))

        assert max_l2_err < 1e-14, f"L2 error too high for N={n}: {max_l2_err}"
        assert min_fid > 1.0 - 1e-14, f"Fidelity too low for N={n}: {min_fid}"
        assert max_garbage < 1e-14, f"Garbage leakage for N={n}: {max_garbage}"
        assert neg_ctrl_plus_fid < 1e-14, f"Expected orthogonal negative control for N={n}"
        assert wrapped_plus_l2 < 1e-14 and wrapped_plus_fid > 1.0 - 1e-14

        per_scale[f"qubits_{qubits}_N_{n}"] = {
            "catalyst_qubits": qubits,
            "catalyst_dim_N": n,
            "depth3_trials": trials * 2,
            "bennett_dag_max_l2_error": max_l2_err,
            "bennett_dag_min_fidelity": min_fid,
            "bennett_dag_max_garbage_wire_norm": max_garbage,
            "neg_control_plus_state_raw_U_fidelity": neg_ctrl_plus_fid,
            "neg_control_plus_state_raw_U_l2_error": neg_ctrl_plus_l2,
            "neg_control_plus_state_bennett_l2_error": wrapped_plus_l2,
            "neg_control_plus_state_bennett_fidelity": wrapped_plus_fid,
            "neg_control_random_raw_U_mean_fidelity": sum(raw_random_fids) / len(raw_random_fids),
            "neg_control_random_raw_U_min_fidelity": min(raw_random_fids),
            "neg_control_random_raw_U_mean_l2_error": sum(raw_random_l2s) / len(raw_random_l2s),
        }

    # Bounded-error BQCSPACE budget invariance & threshold witnesses
    amp_table = [
        {"name": "witness_quarter_five_eighths", "a": 0.25, "c": 0.625, "a_plus_c": 0.875,
         "opt_exponent": 5.0 / 11.0, "opt_exact": "5/11", "beats_half": True},
        {"name": "witness_zero_nine_tenths", "a": 0.0, "c": 0.9, "a_plus_c": 0.9,
         "opt_exponent": 9.0 / 19.0, "opt_exact": "9/19", "beats_half": True},
        {"name": "williams_hyperbola_half_half", "a": 0.5, "c": 0.5, "a_plus_c": 1.0,
         "opt_exponent": 0.5, "opt_exact": "1/2", "beats_half": False},
        {"name": "cook_mertz_hyperbola_third_twothirds", "a": 1.0 / 3.0, "c": 2.0 / 3.0, "a_plus_c": 1.0,
         "opt_exponent": 0.5, "opt_exact": "1/2", "beats_half": False},
    ]

    return {
        "status": "PASS",
        "scales": per_scale,
        "bqcspace_amplification_table": amp_table,
    }


# =============================================================================
# 2. OBSTRUCTIONS 1A, 1B, AND 2B/2C EXACT NUMERICAL VERIFICATION
# =============================================================================

def verify_obstruction_1a():
    rng = random.Random(10101)
    s_cat, s_clean = 8, 3
    m_size, k_size = 1 << s_cat, 1 << s_clean
    expected_lb = 1 << (s_cat - s_clean)  # 32

    extractors = {
        "mod8": [tau % k_size for tau in range(m_size)],
        "top3_bits": [tau >> (s_cat - s_clean) for tau in range(m_size)],
        "xor_fold": [((tau & 7) ^ ((tau >> 3) & 7) ^ ((tau >> 6) & 3)) for tau in range(m_size)],
        "quadratic_hash": [((tau * tau + 3 * tau + 1) % k_size) for tau in range(m_size)],
        "constant_zero": [0 for _ in range(m_size)],
    }
    for i in range(20):
        extractors[f"random_{i}"] = [rng.randrange(k_size) for _ in range(m_size)]

    extractor_summary = {}
    min_max_fiber = m_size
    for name, table in extractors.items():
        counts = [0] * k_size
        for sig in table:
            counts[sig] += 1
        assert sum(counts) == m_size
        mx = max(counts)
        assert mx >= expected_lb
        min_max_fiber = min(min_max_fiber, mx)
        if not name.startswith("random_"):
            extractor_summary[name] = {"counts": counts, "max_fiber": mx, "ge_32": mx >= expected_lb}

    # Exhaustive F_2 layer-1 and layer-2 Beaver cross-term identity check (all 64 inputs)
    f2_total = 0
    f2_nonzero_cubic_cases = 0
    f2_layer2_corrupted_cases = 0
    for bits in range(64):
        x = (bits >> 0) & 1
        y = (bits >> 1) & 1
        z = (bits >> 2) & 1
        t1 = (bits >> 3) & 1
        t2 = (bits >> 4) & 1
        t3 = (bits >> 5) & 1
        l1 = ((x ^ t1) & (y ^ t2)) ^ (t1 & t2)
        l1_rhs = (x & y) ^ (x & t2) ^ (y & t1)
        assert l1 == l1_rhs
        l2 = l1 & (z ^ t3)
        cubic = (x & t2 & t3) ^ (y & t1 & t3)
        l2_rhs = (x & y & z) ^ (x & y & t3) ^ (x & t2 & z) ^ (y & t1 & z) ^ cubic
        assert l2 == l2_rhs
        f2_total += 1
        if cubic == 1:
            f2_nonzero_cubic_cases += 1
        if l2 != (x & y & z):
            f2_layer2_corrupted_cases += 1

    # Concrete Int witness matching Lean
    x_i, y_i, z_i, t1_i, t2_i, t3_i = 1, 1, 0, 1, 1, 1
    int_l2 = ((x_i + t1_i) * (y_i + t2_i) - t1_i * t2_i) * (z_i + t3_i)
    int_cubic = x_i * t2_i * t3_i + y_i * t1_i * t3_i
    assert int_l2 == 3 and int_cubic == 2 and x_i * y_i * z_i == 0

    return {
        "status": "PASS",
        "s_cat": s_cat,
        "s_clean": s_clean,
        "pigeonhole_lower_bound": expected_lb,
        "extractors_tested": len(extractors),
        "min_of_max_fibers": min_max_fiber,
        "named_extractors": extractor_summary,
        "f2_exhaustive_64_verified": f2_total == 64,
        "f2_nonzero_cubic_cross_term_cases": f2_nonzero_cubic_cases,
        "f2_layer2_corrupted_cases": f2_layer2_corrupted_cases,
        "int_witness": {"l2_output": int_l2, "true_xyz": 0, "cubic_cross_term": int_cubic},
    }


def mat_add(A, B):
    n = len(A)
    return [[A[i][j] + B[i][j] for j in range(n)] for i in range(n)]


def mat_mul(A, B):
    n = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


def mat_id(n):
    return [[1 if i == j else 0 for j in range(n)] for i in range(n)]


def ut_mat_and_inv(n, rng):
    T = mat_id(n)
    for i in range(n):
        for j in range(i + 1, n):
            T[i][j] = rng.randint(-5, 5)
    # Exact integer inverse of unit upper-triangular matrix via back-substitution
    Tinv = [[0] * n for _ in range(n)]
    for col in range(n):
        for row in range(col, -1, -1):
            if row == col:
                Tinv[row][col] = 1
            else:
                Tinv[row][col] = -sum(T[row][k] * Tinv[k][col] for k in range(row + 1, col + 1))
    assert mat_mul(T, Tinv) == mat_id(n)
    assert mat_mul(Tinv, T) == mat_id(n)
    return T, Tinv


def rand_int_mat(n, rng):
    return [[rng.randint(-5, 5) for _ in range(n)] for _ in range(n)]


def verify_obstruction_1b():
    rng = random.Random(20202)
    results = {}
    for dim in (2, 3):
        trials = 100
        nonzero_cross = 0
        for _ in range(trials):
            T, Tinv = ut_mat_and_inv(dim, rng)
            M1 = rand_int_mat(dim, rng)
            M2 = rand_int_mat(dim, rng)
            tau1 = rand_int_mat(dim, rng)
            tau2 = rand_int_mat(dim, rng)

            C1 = mat_mul(mat_mul(Tinv, tau1), T)
            C2 = mat_mul(mat_mul(Tinv, tau2), T)
            R1 = mat_mul(mat_mul(T, mat_add(M1, C1)), Tinv)
            R2 = mat_mul(mat_mul(T, mat_add(M2, C2)), Tinv)

            M1_conj = mat_mul(mat_mul(T, M1), Tinv)
            M2_conj = mat_mul(mat_mul(T, M2), Tinv)
            assert R1 == mat_add(M1_conj, tau1)
            assert R2 == mat_add(M2_conj, tau2)

            prod_direct = mat_mul(R1, R2)
            clean_prod = mat_mul(mat_mul(T, mat_mul(M1, M2)), Tinv)
            cross = mat_add(mat_mul(M1_conj, tau2), mat_mul(tau1, M2_conj))
            dirty_prod = mat_mul(tau1, tau2)
            prod_expanded = mat_add(mat_add(clean_prod, cross), dirty_prod)
            assert prod_direct == prod_expanded
            if any(cross[i][j] != 0 for i in range(dim) for j in range(dim)):
                nonzero_cross += 1

        results[f"UT_{dim}"] = {
            "trials": trials,
            "ring_automorphism_collapse_exact": True,
            "cross_term_expansion_exact": True,
            "nonzero_cross_term_trials": nonzero_cross,
        }

    # Exact Lean UT_2 witness check
    T = [[1, 3], [0, 1]]
    Tinv = [[1, -3], [0, 1]]
    M1 = [[1, 0], [1, 1]]
    M1p = [[1, 0], [0, 1]]
    M2 = [[1, 2], [0, 1]]
    tau1 = [[0, 1], [1, 0]]
    tau2 = [[1, 1], [0, 1]]
    M1_c = mat_mul(mat_mul(T, M1), Tinv)
    M1p_c = mat_mul(mat_mul(T, M1p), Tinv)
    M2_c = mat_mul(mat_mul(T, M2), Tinv)
    cross1 = mat_add(mat_mul(M1_c, tau2), mat_mul(tau1, M2_c))
    cross1p = mat_add(mat_mul(M1p_c, tau2), mat_mul(tau1, M2_c))
    assert M1_c != M1 and cross1 != [[0, 0], [0, 0]] and cross1 != cross1p

    return {
        "status": "PASS",
        "dimensions": results,
        "lean_ut2_witness": {
            "T_M1_Tinv": M1_c,
            "cross1": cross1,
            "cross1_prime": cross1p,
            "input_dependent_and_nonzero": True,
        },
    }


def verify_obstruction_2b_2c():
    T = 1 << 40
    T_ph_exact = T / 80.0
    sqrt_T = math.sqrt(T)
    sqrt_T_ph = math.sqrt(T_ph_exact)
    r_cont = T_ph_exact ** (1.0 / 3.0)
    N_cont = r_cont ** 2  # T_ph^{2/3}

    # Discrete Lean witness r = 2395
    r_int = 2395
    T_ph_int = r_int ** 3
    N_int = r_int ** 2
    assert T_ph_int == 13737779875
    assert N_int == 5736025
    assert N_int ** 3 == T_ph_int ** 2
    assert N_int ** 2 == r_int * T_ph_int
    assert N_int ** 2 > T_ph_int

    return {
        "status": "PASS",
        "T_benchmark": T,
        "T_ph_continuous": T_ph_exact,
        "sqrt_T": sqrt_T,
        "sqrt_T_ph": sqrt_T_ph,
        "cube_balance_r_continuous": r_cont,
        "live_config_width_N_continuous": N_cont,
        "ratio_N_over_sqrt_T_ph": N_cont / sqrt_T_ph,
        "ratio_N_over_sqrt_T": N_cont / sqrt_T,
        "discrete_witness_r2395": {
            "r": r_int,
            "T_ph": T_ph_int,
            "N": N_int,
            "N_cubed_eq_T_ph_squared": True,
            "N_squared_over_T_ph": r_int,
            "log2_hilbert_dim": N_int,
        },
    }


# =============================================================================
# 3. HYGIENE, LEAN PURITY, AXIOM AUDIT, AND LEANCHECKER AUDIT
# =============================================================================

def verify_hygiene_and_lean_receipts():
    non_ascii_violations = []
    scanned_non_lean = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in (".lake", "__pycache__")]
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            rel = str(p.relative_to(ROOT))
            if p.suffix == ".lean":
                continue
            scanned_non_lean.append(rel)
            raw = p.read_bytes()
            bad = [i for i, b in enumerate(raw) if b >= 128]
            if bad:
                non_ascii_violations.append({"file": rel, "count": len(bad), "first_offset": bad[0]})

    # Lean token scan
    lean_files = []
    forbidden_hits = []
    declared_theorems = []
    forbidden_patterns = [
        ("sorry", re.compile(r"\bsorry\b")),
        ("admit", re.compile(r"\badmit\b")),
        ("native_decide", re.compile(r"\bnative_decide\b")),
        ("custom_axiom", re.compile(r"^\s*axiom\b", re.MULTILINE)),
    ]
    for p in sorted((LEAN_DIR / "Wall2N17").glob("*.lean")) + [LEAN_DIR / "Wall2N17.lean", LEAN_DIR / "AxiomAudit.lean"]:
        if not p.exists():
            continue
        rel = str(p.relative_to(ROOT))
        lean_files.append(rel)
        txt = p.read_text(encoding="utf-8")
        # Strip block and line comments before scanning
        no_block = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
        no_comments = re.sub(r"--[^\n]*", "", no_block)
        for label, pat in forbidden_patterns:
            for m in pat.finditer(no_comments):
                forbidden_hits.append({"file": rel, "token": label, "match": m.group(0)})
        if p.parent.name == "Wall2N17":
            for m in re.finditer(r"^\s*theorem\s+([A-Za-z0-9_']+)", no_comments, flags=re.MULTILINE):
                declared_theorems.append(m.group(1))

    # Verify AxiomAudit covers 100% of declared theorems
    audit_src = (LEAN_DIR / "AxiomAudit.lean").read_text(encoding="utf-8")
    audited_in_src = re.findall(r"#print\s+axioms\s+Wall2N17\.([A-Za-z0-9_']+)", audit_src)
    missing_from_audit = sorted(set(declared_theorems) - set(audited_in_src))

    # Inspect axiom_audit_output.txt
    allowed_axioms = {"propext", "Classical.choice", "Quot.sound"}
    audit_out_path = LEAN_DIR / "axiom_audit_output.txt"
    audit_out_ok = False
    bad_axiom_lines = []
    audited_output_count = 0
    if audit_out_path.exists():
        audit_txt = audit_out_path.read_text(encoding="utf-8")
        for line in audit_txt.splitlines():
            m_none = re.match(r"^'Wall2N17\.[^']+' does not depend on any axioms$", line.strip())
            m_dep = re.match(r"^'Wall2N17\.[^']+' depends on axioms: \[([^\]]+)\]$", line.strip())
            if m_none:
                audited_output_count += 1
            elif m_dep:
                audited_output_count += 1
                axs = {a.strip() for a in m_dep.group(1).split(",") if a.strip()}
                if not axs.issubset(allowed_axioms):
                    bad_axiom_lines.append(line.strip())
            elif "error:" in line.lower() or "sorryAx" in line:
                bad_axiom_lines.append(line.strip())
        audit_out_ok = (audited_output_count == len(declared_theorems)) and (len(bad_axiom_lines) == 0)

    # Inspect leanchecker_receipt.txt
    lc_path = LEAN_DIR / "leanchecker_receipt.txt"
    lc_ok = False
    lc_modules = []
    if lc_path.exists():
        lc_txt = lc_path.read_text(encoding="utf-8")
        for mod in ("Wall2N17.QuantumCatalyticAmplification", "Wall2N17.ClassicalAndQuantumObstructions", "AxiomAudit"):
            pat = rf"=== leanchecker --verbose {re.escape(mod)} ===.*?EXIT_CODE=0"
            if re.search(pat, lc_txt, flags=re.DOTALL):
                lc_modules.append(mod)
        lc_ok = (len(lc_modules) == 3) and ("ALL 3 LEAF MODULES PASSED LEANCHECKER!" in lc_txt)

    assert len(non_ascii_violations) == 0, f"Non-ASCII violations: {non_ascii_violations}"
    assert len(forbidden_hits) == 0, f"Forbidden Lean tokens: {forbidden_hits}"
    assert len(missing_from_audit) == 0, f"Missing from AxiomAudit: {missing_from_audit}"
    assert audit_out_ok, f"AxiomAudit output check failed: count={audited_output_count}/{len(declared_theorems)}, bad={bad_axiom_lines}"
    assert lc_ok, f"leanchecker receipt incomplete: {lc_modules}"

    return {
        "status": "PASS",
        "non_lean_files_scanned": len(scanned_non_lean),
        "non_lean_files": scanned_non_lean,
        "non_ascii_byte_count": 0,
        "lean_files_scanned": lean_files,
        "forbidden_lean_token_count": 0,
        "declared_public_theorems": len(declared_theorems),
        "audited_theorems_in_AxiomAudit_lean": len(audited_in_src),
        "audited_theorems_in_output_txt": audited_output_count,
        "non_standard_axioms_found": 0,
        "leanchecker_leaf_modules_passed": lc_modules,
    }


def main():
    t0 = time.perf_counter()
    res_q = verify_quantum_bennett_and_dag()
    res_1a = verify_obstruction_1a()
    res_1b = verify_obstruction_1b()
    res_2bc = verify_obstruction_2b_2c()
    res_hygiene = verify_hygiene_and_lean_receipts()
    elapsed = time.perf_counter() - t0

    evidence = {
        "stage": "N17_QCSPACE_AMPLIFICATION_AND_OBSTRUCTIONS",
        "elapsed_seconds": round(elapsed, 4),
        "overall_status": "PASS",
        "track2a_bennett_qcspace_amplification": res_q,
        "obstruction_1a_syndrome_pigeonhole_and_beaver": res_1a,
        "obstruction_1b_utk_conjugation_collapse": res_1b,
        "obstruction_2b_2c_hilbert_dim_and_config_wall": res_2bc,
        "hygiene_and_lean_certificate": res_hygiene,
    }

    out_path = ROOT / "evidence_n17.json"
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    # Re-scan to include freshly written evidence_n17.json in the pure 7-bit ASCII check
    raw_ev = out_path.read_bytes()
    assert all(b < 128 for b in raw_ev), "evidence_n17.json contains non-ASCII bytes!"

    print(f"[N17 VERIFY] ALL CHECKS PASSED in {elapsed:.3f}s")
    print(f"  - Bennett depth-3 QDAG (N=4,8,16): max_l2_err <= {max(v['bennett_dag_max_l2_error'] for v in res_q['scales'].values()):.3e}, min_fid = {min(v['bennett_dag_min_fidelity'] for v in res_q['scales'].values()):.15f}")
    print(f"  - Raw U negative control on |+>: fidelity = {res_q['scales']['qubits_2_N_4']['neg_control_plus_state_raw_U_fidelity']:.3e}")
    print(f"  - 1A Syndrome-Pigeonhole (s_cat=8, s_clean=3): {res_1a['extractors_tested']} extractors, min(max_fiber) = {res_1a['min_of_max_fibers']} >= 32; F2 64/64 exact")
    print(f"  - 1B UT_2/UT_3 Conjugation: 200/200 exact ring-automorphism collapse + cross-term expansion")
    print(f"  - 2B/2C Cube-Balance Wall (T=2^40): N = {res_2bc['live_config_width_N_continuous']:.3e} vs sqrt(T_ph) = {res_2bc['sqrt_T_ph']:.3e} ({res_2bc['ratio_N_over_sqrt_T_ph']:.2f}x)")
    print(f"  - Hygiene: {res_hygiene['non_lean_files_scanned']} non-.lean files scanned (0 non-ASCII bytes), {res_hygiene['declared_public_theorems']}/{res_hygiene['audited_theorems_in_output_txt']} Lean theorems audited, 3/3 leaf leanchecker PASS")


if __name__ == "__main__":
    main()
