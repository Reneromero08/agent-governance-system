#!/usr/bin/env python3
"""
QCAT_HOLO Wave 1 (qcat_v1): Exact Qubit Catalysis, Renyi Entropy Cone,
Correlated Catalysis S_1 Collapse, & [[5,1,3]] Holographic Perfect-Tensor Catalyst.

Pure 7-bit ASCII, deterministic seed, exact complex statevector + purification
reference R verification, plus embedded zero-Mathlib Lean 4.37.1 check.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import time
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
LEAN_FILE = HERE / "qcat_v1_unitary_catalysis_and_renyi_cone.lean"
OUT_JSON = HERE / "qcat_v1_holographic_catalysis_results.json"
LEAN_BIN = Path(
    "/home/reneshizzle/.elan/toolchains/leanprover--lean4---v4.37.1/bin/lean"
)

I2 = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
X2 = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
Z2 = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
Y2 = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
H2 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)


def apply_single_qubit_gate(
    state: np.ndarray, n_qubits: int, target: int, gate: np.ndarray
) -> np.ndarray:
    """Apply a 2x2 gate to qubit `target` (0 = most significant bit)."""
    psi = state.reshape((2,) * n_qubits)
    psi = np.tensordot(gate, psi, axes=([1], [target]))
    psi = np.moveaxis(psi, 0, target)
    return psi.reshape(-1)


def apply_controlled_pauli_xz(
    state: np.ndarray,
    n_qubits: int,
    ctrl: int | None,
    targets: List[int],
    x_bits: List[int],
    z_bits: List[int],
    adjoint: bool = False,
) -> np.ndarray:
    """Apply P = X^x Z^z (or P^dagger = Z^z X^x) on `targets`, optionally controlled on `ctrl`."""
    psi = state.reshape((2,) * n_qubits).copy()
    if ctrl is None:
        sub = psi
    else:
        sl = [slice(None)] * n_qubits
        sl[ctrl] = 1
        sub = psi[tuple(sl)]

    # Map qubit indices inside sub-tensor
    def map_idx(q: int) -> int:
        if ctrl is None:
            return q
        return q if q < ctrl else q - 1

    # Order: forward is X^x (Z^z |v>) -> apply Z^z first, then X^x.
    # Adjoint is Z^z (X^x |v>) -> apply X^x first, then Z^z.
    ops = [("Z", Z2), ("X", X2)] if not adjoint else [("X", X2), ("Z", Z2)]
    for name, mat in ops:
        bits = z_bits if name == "Z" else x_bits
        for q, b in zip(targets, bits):
            if b:
                ax = map_idx(q)
                sub = np.tensordot(mat, sub, axes=([1], [ax]))
                sub = np.moveaxis(sub, 0, ax)

    if ctrl is None:
        return sub.reshape(-1)
    sl = [slice(None)] * n_qubits
    sl[ctrl] = 1
    psi[tuple(sl)] = sub
    return psi.reshape(-1)


def haar_random_state(rng: np.random.Generator, dim: int) -> np.ndarray:
    re = rng.normal(size=dim)
    im = rng.normal(size=dim)
    v = re + 1.0j * im
    return v / np.linalg.norm(v)


def symplectic_ip(x1: List[int], x2: List[int], y1: List[int], y2: List[int]) -> int:
    acc = 0
    for a1, a2, b1, b2 in zip(x1, x2, y1, y2):
        acc ^= (a1 & b2) ^ (a2 & b1)
    return acc


def bit_ip(x: List[int], y: List[int]) -> int:
    acc = 0
    for a, b in zip(x, y):
        acc ^= a & b
    return acc


# ============================================================================
# Part 1: Type 1 QCSPACE Exact Unitary Statevector + Entangled Reference R
# ============================================================================

def run_part1_qcspace(rng: np.random.Generator) -> Dict[str, object]:
    # 1A: r=3, c_cross=0 Quantum Pauli Symplectic Commutator on d=1..4 dirty qubits + R
    pauli_r3_summary = []
    for d in [1, 2, 3, 4]:
        n_q = 1 + 2 * d  # qubit 0 = Bob clean C, qubits 1..d = dirty T, qubits d+1..2d = ref R
        t_qs = list(range(1, d + 1))
        dim_tr = 1 << (2 * d)
        max_prob_err = 0.0
        max_tr_state_err = 0.0
        max_tr_rdm_err = 0.0
        errors = 0

        if d == 1:
            # Exhaustive over all 16 (x1, x2, y1, y2) pairs x 8 Haar-entangled (T, R) states
            cases = []
            for m in range(16):
                x1 = [(m >> 0) & 1]
                x2 = [(m >> 1) & 1]
                y1 = [(m >> 2) & 1]
                y2 = [(m >> 3) & 1]
                for _ in range(8):
                    cases.append((x1, x2, y1, y2))
        else:
            cases = []
            for _ in range(25):
                x1 = rng.integers(0, 2, size=d).tolist()
                x2 = rng.integers(0, 2, size=d).tolist()
                y1 = rng.integers(0, 2, size=d).tolist()
                y2 = rng.integers(0, 2, size=d).tolist()
                cases.append((x1, x2, y1, y2))

        for x1, x2, y1, y2 in cases:
            psi_tr_in = haar_random_state(rng, dim_tr)
            # Initial state: |0>_C tensor |psi_tr_in>
            state = np.zeros(1 << n_q, dtype=np.complex128)
            state[:dim_tr] = psi_tr_in
            # Step 0: H(C)
            state = apply_single_qubit_gate(state, n_q, 0, H2)
            # Step 1 (Alice local): P_A on T
            state = apply_controlled_pauli_xz(state, n_q, None, t_qs, x1, x2, adjoint=False)
            # Crossing 1 (A->B): Bob controlled-P_B on T controlled by C
            state = apply_controlled_pauli_xz(state, n_q, 0, t_qs, y1, y2, adjoint=False)
            # Crossing 2 (B->A): Alice P_A^dagger on T
            state = apply_controlled_pauli_xz(state, n_q, None, t_qs, x1, x2, adjoint=True)
            # Crossing 3 (A->B): Bob controlled-P_B^dagger on T controlled by C
            state = apply_controlled_pauli_xz(state, n_q, 0, t_qs, y1, y2, adjoint=True)
            # Step 5: H(C)
            state = apply_single_qubit_gate(state, n_q, 0, H2)

            want = symplectic_ip(x1, x2, y1, y2)
            branch0 = state[:dim_tr]
            branch1 = state[dim_tr:]
            p_want = float(np.vdot(branch1 if want == 1 else branch0,
                                   branch1 if want == 1 else branch0).real)
            psi_tr_out = branch1 if want == 1 else branch0

            prob_err = abs(1.0 - p_want)
            state_err = float(np.linalg.norm(psi_tr_out - psi_tr_in))
            # Check exact reduced density matrix of (T, R) by tracing out C
            rho_tr_in = np.outer(psi_tr_in, psi_tr_in.conj())
            rho_tr_out = np.outer(branch0, branch0.conj()) + np.outer(branch1, branch1.conj())
            rdm_err = float(np.linalg.norm(rho_tr_out - rho_tr_in, ord="fro"))

            max_prob_err = max(max_prob_err, prob_err)
            max_tr_state_err = max(max_tr_state_err, state_err)
            max_tr_rdm_err = max(max_tr_rdm_err, rdm_err)
            if prob_err > 1e-12 or state_err > 1e-12 or rdm_err > 1e-12:
                errors += 1

        pauli_r3_summary.append({
            "dirty_qubits_d": d,
            "total_qubits_with_C_and_R": n_q,
            "ip_bits_computed": 2 * d,
            "clean_qubits_crossing": 0,
            "crossings_r": 3,
            "trials": len(cases),
            "errors": errors,
            "max_prob_err": round(max_prob_err, 16),
            "max_tr_state_err": round(max_tr_state_err, 16),
            "max_tr_rdm_fro_err": round(max_tr_rdm_err, 16),
        })

    # 1B: Exhaustive programmatic check of classical r=3, c_cross=0, d=1 impossibility for IP_2
    # Check all 16 truth tables of f1(x, d0=0):
    #   - If non-constant: must fail size-4 pigeonhole on (m1, m3) at y=(1,0) or y=(0,1).
    #   - If constant: all 8 f2(y, c0) maps collide on two distinct nonzero y's, forcing m3
    #     (1 bit) to separate >= 3 distinct (IP_2(x, ya), IP_2(x, yb)) output pairs -> impossible.
    non_const_killed = 0
    const_f2_killed = 0
    for tt in range(16):
        vals = [(tt >> x) & 1 for x in range(4)]  # x = 2*x1 + x2
        if len(set(vals)) > 1:
            found_witness = False
            for y1, y2 in [(1, 0), (0, 1)]:
                pairs = set()
                for x in range(4):
                    x1, x2 = (x >> 1) & 1, x & 1
                    pairs.add((vals[x], (x1 & y1) ^ (x2 & y2)))
                if len(pairs) >= 3:
                    found_witness = True
                    break
            assert found_witness
            non_const_killed += 1
        else:
            for f2_mask in range(8):
                m2_01 = (f2_mask >> 0) & 1
                m2_10 = (f2_mask >> 1) & 1
                m2_11 = (f2_mask >> 2) & 1
                ys = [((0, 1), m2_01), ((1, 0), m2_10), ((1, 1), m2_11)]
                collided = False
                for i in range(3):
                    for j in range(i + 1, 3):
                        if ys[i][1] == ys[j][1]:
                            ya, yb = ys[i][0], ys[j][0]
                            out_pairs = set()
                            for x in range(4):
                                x1, x2 = (x >> 1) & 1, x & 1
                                out_pairs.add((
                                    (x1 & ya[0]) ^ (x2 & ya[1]),
                                    (x1 & yb[0]) ^ (x2 & yb[1]),
                                ))
                            assert len(out_pairs) == 4  # 1-bit m3 can separate at most 2
                            collided = True
                assert collided
                const_f2_killed += 1

    # 1C: Dirty-ancilla C^k Z using ONLY 3-qubit CCX/CCZ gates and 0 clean ancillas
    def apply_ccx(state: np.ndarray, n_q: int, c0: int, c1: int, tgt: int) -> np.ndarray:
        psi = state.reshape((2,) * n_q).copy()
        sl0 = [slice(None)] * n_q
        sl1 = [slice(None)] * n_q
        sl0[c0] = 1
        sl0[c1] = 1
        sl0[tgt] = 0
        sl1[c0] = 1
        sl1[c1] = 1
        sl1[tgt] = 1
        tmp = psi[tuple(sl0)].copy()
        psi[tuple(sl0)] = psi[tuple(sl1)]
        psi[tuple(sl1)] = tmp
        return psi.reshape(-1)

    def apply_ccz(state: np.ndarray, n_q: int, c0: int, c1: int, c2: int) -> np.ndarray:
        psi = state.reshape((2,) * n_q).copy()
        sl = [slice(None)] * n_q
        sl[c0] = 1
        sl[c1] = 1
        sl[c2] = 1
        psi[tuple(sl)] *= -1.0
        return psi.reshape(-1)

    def apply_dirty_ckz(
        state: np.ndarray, n_q: int, ctrls: List[int], dirty: List[int]
    ) -> np.ndarray:
        if len(ctrls) == 3:
            assert len(dirty) == 0
            return apply_ccz(state, n_q, ctrls[0], ctrls[1], ctrls[2])
        c0, c1, rest = ctrls[0], ctrls[1], ctrls[2:]
        t_head, t_tail = dirty[0], dirty[1:]
        sub_ctrls = [t_head] + rest
        state = apply_ccx(state, n_q, c0, c1, t_head)
        state = apply_dirty_ckz(state, n_q, sub_ctrls, t_tail)
        state = apply_ccx(state, n_q, c0, c1, t_head)
        state = apply_dirty_ckz(state, n_q, sub_ctrls, t_tail)
        return state

    ckz_summary = []
    for k_ctrl in [3, 4, 5, 6]:
        n_dirty = k_ctrl - 3
        n_ref = max(1, n_dirty)  # Untouched reference entangled with dirty qubits
        n_q = k_ctrl + n_dirty + n_ref
        ctrls = list(range(0, k_ctrl))
        dirty = list(range(k_ctrl, k_ctrl + n_dirty))
        max_amp_err = 0.0
        trials = 10
        errors = 0
        for _ in range(trials):
            psi_in = haar_random_state(rng, 1 << n_q)
            psi_out = apply_dirty_ckz(psi_in, n_q, ctrls, dirty)
            # Exact expected output: multiply basis states with all ctrls==1 by -1
            expected = psi_in.reshape((2,) * n_q).copy()
            sl = [slice(None)] * n_q
            for c_q in ctrls:
                sl[c_q] = 1
            expected[tuple(sl)] *= -1.0
            err = float(np.linalg.norm(psi_out - expected.reshape(-1)))
            max_amp_err = max(max_amp_err, err)
            if err > 1e-12:
                errors += 1
        ckz_summary.append({
            "controls_k": k_ctrl,
            "dirty_ancillas": n_dirty,
            "clean_ancillas": 0,
            "entangled_ref_qubits": n_ref,
            "total_qubits": n_q,
            "trials": trials,
            "errors": errors,
            "max_statevector_err": round(max_amp_err, 16),
        })

    # 1D: r=1 Superdense (2*c bits vs classical c bits) & r=2 Catalytic Bell Phase-Kickback
    def apply_cnot(state: np.ndarray, n_q: int, ctrl: int, tgt: int) -> np.ndarray:
        psi = state.reshape((2,) * n_q).copy()
        sl0 = [slice(None)] * n_q
        sl1 = [slice(None)] * n_q
        sl0[ctrl] = 1
        sl0[tgt] = 0
        sl1[ctrl] = 1
        sl1[tgt] = 1
        tmp = psi[tuple(sl0)].copy()
        psi[tuple(sl0)] = psi[tuple(sl1)]
        psi[tuple(sl1)] = tmp
        return psi.reshape(-1)

    superdense_summary = []
    for c_q in [1, 2, 3]:
        # Build |Phi+>^{\otimes c_q} on qubits 1..2*c_q (A_i = 1+i, B_i = 1+c_q+i), C = 0
        n_q = 1 + 2 * c_q
        dim_ab = 1 << (2 * c_q)
        phi_c = np.zeros(dim_ab, dtype=np.complex128)
        for m in range(1 << c_q):
            idx = (m << c_q) | m
            phi_c[idx] = 1.0 / math.sqrt(1 << c_q)

        a_qs = list(range(1, 1 + c_q))
        b_qs = list(range(1 + c_q, 1 + 2 * c_q))

        # Verify r=1 superdense (c_q qubits -> 2*c_q bits)
        r1_errors = 0
        r1_max_err = 0.0
        n_r1_checks = 1 << (2 * c_q)
        for msg in range(n_r1_checks):
            x_z = [(msg >> (c_q + i)) & 1 for i in range(c_q)]
            x_x = [(msg >> i) & 1 for i in range(c_q)]
            st = phi_c.copy()
            # Alice applies Z^{x_z} X^{x_x} on A_i (0..c_q-1 in 2*c_q system)
            st = apply_controlled_pauli_xz(
                st, 2 * c_q, None, list(range(c_q)), x_x, x_z, adjoint=True
            )
            # Wait: Z^z X^x is adjoint=True in our convention (X first, then Z).
            # Bob applies CNOT(A_i -> B_i), then H(A_i)
            for i in range(c_q):
                st = apply_cnot(st, 2 * c_q, i, c_q + i)
                st = apply_single_qubit_gate(st, 2 * c_q, i, H2)
            # Expected computational basis index: A bits = x_z, B bits = x_x
            target_idx = 0
            for i in range(c_q):
                target_idx = (target_idx << 1) | x_z[i]
            for i in range(c_q):
                target_idx = (target_idx << 1) | x_x[i]
            prob = float(abs(st[target_idx]) ** 2)
            err = abs(1.0 - prob)
            r1_max_err = max(r1_max_err, err)
            if err > 1e-12:
                r1_errors += 1

        # Verify r=2 catalytic Bell phase-kickback (IP_{2c} exact, |Phi+>^c restored exact)
        r2_errors = 0
        r2_max_prob_err = 0.0
        r2_max_bell_err = 0.0
        r2_trials = 24
        for _ in range(r2_trials):
            x_z = rng.integers(0, 2, size=c_q).tolist()
            x_x = rng.integers(0, 2, size=c_q).tolist()
            y_z = rng.integers(0, 2, size=c_q).tolist()
            y_x = rng.integers(0, 2, size=c_q).tolist()
            st = np.zeros(1 << n_q, dtype=np.complex128)
            st[:dim_ab] = phi_c
            st = apply_single_qubit_gate(st, n_q, 0, H2)
            # Controlled on C=1, Alice encodes Z^{x_z} X^{x_x} on A_qs
            st = apply_controlled_pauli_xz(st, n_q, 0, a_qs, x_x, x_z, adjoint=True)
            # Round 1 (A->B): Bob Bell-decodes (CNOT then H)
            for i in range(c_q):
                st = apply_cnot(st, n_q, a_qs[i], b_qs[i])
                st = apply_single_qubit_gate(st, n_q, a_qs[i], H2)
            # Bob applies phase (-1)^(IP_{2c}((A, B), (y_z, y_x)))
            psi = st.reshape(2, dim_ab)
            for idx in range(dim_ab):
                u_z = [(idx >> (2 * c_q - 1 - i)) & 1 for i in range(c_q)]
                u_x = [(idx >> (c_q - 1 - i)) & 1 for i in range(c_q)]
                if bit_ip(u_z + u_x, y_z + y_x) == 1:
                    psi[:, idx] *= -1.0
            st = psi.reshape(-1)
            # Bob Bell-encodes (H then CNOT)
            for i in range(c_q):
                st = apply_single_qubit_gate(st, n_q, a_qs[i], H2)
                st = apply_cnot(st, n_q, a_qs[i], b_qs[i])
            # Round 2 (B->A): Controlled on C=1, Alice uncomputes (X^{x_x} Z^{x_z})
            st = apply_controlled_pauli_xz(st, n_q, 0, a_qs, x_x, x_z, adjoint=False)
            st = apply_single_qubit_gate(st, n_q, 0, H2)

            want = bit_ip(x_z + x_x, y_z + y_x)
            br = st[dim_ab:] if want == 1 else st[:dim_ab]
            p_want = float(np.vdot(br, br).real)
            bell_err = float(np.linalg.norm(br - phi_c))
            r2_max_prob_err = max(r2_max_prob_err, abs(1.0 - p_want))
            r2_max_bell_err = max(r2_max_bell_err, bell_err)
            if abs(1.0 - p_want) > 1e-12 or bell_err > 1e-12:
                r2_errors += 1

        superdense_summary.append({
            "clean_qubits_c": c_q,
            "classical_v444_r1_bits": c_q,
            "quantum_r1_superdense_bits": 2 * c_q,
            "r1_checks": n_r1_checks,
            "r1_errors": r1_errors,
            "r1_max_prob_err": round(r1_max_err, 16),
            "r2_catalytic_ip_bits": 2 * c_q,
            "r2_trials": r2_trials,
            "r2_errors": r2_errors,
            "r2_max_prob_err": round(r2_max_prob_err, 16),
            "r2_max_bell_restore_err": round(r2_max_bell_err, 16),
        })

    return {
        "pauli_symplectic_r3_c0_live": pauli_r3_summary,
        "classical_r3_c0_d1_impossibility_audit": {
            "non_constant_f1_tables_killed": non_const_killed,
            "constant_f1_x_f2_tables_killed": const_f2_killed,
            "valid_classical_protocols_found": 0,
        },
        "dirty_ancilla_ckz_live": ckz_summary,
        "superdense_r1_and_catalytic_r2_live": superdense_summary,
    }


# ============================================================================
# Part 2: Type 2 Jonathan-Plenio Trumping, Renyi Cone, & Correlated S_1 Collapse
# ============================================================================

def renyi_entropy(probs: np.ndarray, alpha: float) -> float:
    p = probs[probs > 1e-15]
    if alpha == 0.0:
        return float(math.log2(len(p)))
    if math.isinf(alpha):
        return float(-math.log2(float(np.max(p))))
    if abs(alpha - 1.0) < 1e-12:
        return float(-np.sum(p * np.log2(p)))
    return float((1.0 / (1.0 - alpha)) * math.log2(float(np.sum(p ** alpha))))


def build_majorization_doubly_stochastic(p_target: np.ndarray, q_source: np.ndarray) -> np.ndarray:
    """Explicit doubly-stochastic matrix D satisfying D @ q_source = p_target via T-transforms."""
    n = len(p_target)
    cur = q_source.astype(np.float64).copy()
    D = np.eye(n, dtype=np.float64)
    # Iteratively transfer excess mass from cur[i] > p_target[i] to cur[j] < p_target[j]
    for _ in range(200):
        diff = cur - p_target
        if np.max(np.abs(diff)) < 1e-14:
            break
        # Find largest index i with diff[i] > 0 and smallest index j > i with diff[j] < 0
        pos = [i for i in range(n) if diff[i] > 1e-14]
        neg = [j for j in range(n) if diff[j] < -1e-14]
        moved = False
        for i in reversed(pos):
            for j in neg:
                if cur[i] > cur[j] + 1e-15:
                    delta = min(diff[i], -diff[j])
                    lam = delta / (cur[i] - cur[j])
                    # T-transform on (i, j)
                    T = np.eye(n, dtype=np.float64)
                    T[i, i] = 1.0 - lam
                    T[j, j] = 1.0 - lam
                    T[i, j] = lam
                    T[j, i] = lam
                    D = T @ D
                    cur = T @ cur
                    moved = True
                    break
            if moved:
                break
        if not moved:
            break
    return D


def run_part2_renyi_and_correlated_catalysis() -> Dict[str, object]:
    p = np.array([0.40, 0.40, 0.10, 0.10], dtype=np.float64)
    q = np.array([0.50, 0.25, 0.25, 0.00], dtype=np.float64)
    c = np.array([0.60, 0.40], dtype=np.float64)

    alphas = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, float("inf")]
    renyi_table = []
    for a in alphas:
        sp = renyi_entropy(p, a)
        sq = renyi_entropy(q, a)
        renyi_table.append({
            "alpha": "inf" if math.isinf(a) else a,
            "S_alpha_p": round(sp, 6),
            "S_alpha_q": round(sq, 6),
            "p_strictly_higher_entropy": bool(sp > sq + 1e-12),
        })

    pc = np.sort(np.kron(p, c))[::-1]
    qc = np.sort(np.kron(q, c))[::-1]
    pc_cum = np.cumsum(pc)
    qc_cum = np.cumsum(qc)
    D = build_majorization_doubly_stochastic(pc, qc)
    ds_err = float(np.linalg.norm(D @ qc - pc, ord=1))
    ds_row_err = float(np.max(np.abs(D.sum(axis=1) - 1.0)))
    ds_col_err = float(np.max(np.abs(D.sum(axis=0) - 1.0)))
    ds_min = float(np.min(D))
    assert ds_err < 1e-12 and ds_row_err < 1e-12 and ds_col_err < 1e-12 and ds_min >= -1e-15

    # 2B: Correlated Catalysis S_1 Collapse (exact 8x8 permutation unitary U_AC!)
    # rho_A = diag(0.40, 0.40, 0.20, 0.00), rho_C = diag(0.60, 0.40)
    # Bijection on (a in 0..3, c in 0..1) encoded as idx = 2*a + c:
    #   (0,0)->(0,0), (1,0)->(0,1), (2,0)->(1,0), (3,0)->(3,1),
    #   (0,1)->(2,0), (2,1)->(3,0), (1,1)->(1,1), (3,1)->(2,1)
    rho_A = np.diag([0.40, 0.40, 0.20, 0.00]).astype(np.complex128)
    rho_C = np.diag([0.60, 0.40]).astype(np.complex128)
    perm_map = {
        (0, 0): (0, 0),
        (1, 0): (0, 1),
        (2, 0): (1, 0),
        (3, 0): (3, 1),
        (0, 1): (2, 0),
        (2, 1): (3, 0),
        (1, 1): (1, 1),
        (3, 1): (2, 1),
    }
    U_AC = np.zeros((8, 8), dtype=np.complex128)
    for (a_in, c_in), (a_out, c_out) in perm_map.items():
        U_AC[2 * a_out + c_out, 2 * a_in + c_in] = 1.0
    assert float(np.linalg.norm(U_AC.conj().T @ U_AC - np.eye(8))) < 1e-14

    rho_AC_in = np.kron(rho_A, rho_C)
    rho_AC_out = U_AC @ rho_AC_in @ U_AC.conj().T
    # Partial traces
    t4 = rho_AC_out.reshape(4, 2, 4, 2)
    sigma_A = np.trace(t4, axis1=1, axis2=3)
    rho_C_out = np.trace(t4, axis1=0, axis2=2)

    c_marginal_err = float(np.linalg.norm(rho_C_out - rho_C, ord="fro"))
    assert c_marginal_err < 1e-14

    p_in = np.real(np.diag(rho_A))
    p_out = np.real(np.diag(sigma_A))
    s1_in = renyi_entropy(p_in, 1.0)
    s1_out = renyi_entropy(p_out, 1.0)
    sinf_in = renyi_entropy(p_in, float("inf"))
    sinf_out = renyi_entropy(p_out, float("inf"))
    # Joint entropy is invariant under unitary U_AC, so mutual info I(A:C) = S1(sigma_A) - S1(rho_A)
    p_joint_out = np.real(np.diag(rho_AC_out))
    s1_joint_out = renyi_entropy(p_joint_out, 1.0)
    s1_c = renyi_entropy(np.real(np.diag(rho_C)), 1.0)
    mutual_info_ac = s1_out + s1_c - s1_joint_out

    assert sinf_out < sinf_in - 1e-6  # Strictly forbids ALL uncorrelated catalysts!
    assert s1_out > s1_in + 1e-6      # Strictly obeys von Neumann / Ryu-Takayanagi S_1 law!

    return {
        "jonathan_plenio_trumping": {
            "p": p.tolist(),
            "q": q.tolist(),
            "catalyst_c": c.tolist(),
            "flat_majorization_holds": False,
            "catalytic_majorization_holds": bool(np.all(pc_cum <= qc_cum + 1e-12)),
            "tight_vertex_k4_pc_eq_qc": [round(float(pc_cum[3]), 6), round(float(qc_cum[3]), 6)],
            "explicit_birkhoff_channel_l1_err": round(ds_err, 16),
            "renyi_cone_spectrum": renyi_table,
        },
        "correlated_catalysis_s1_collapse": {
            "rho_A_diag": [round(float(v), 6) for v in p_in],
            "sigma_A_diag": [round(float(v), 6) for v in p_out],
            "catalyst_rho_C_diag": [0.6, 0.4],
            "catalyst_marginal_fro_err": round(c_marginal_err, 16),
            "S_inf_rho_A": round(sinf_in, 6),
            "S_inf_sigma_A": round(sinf_out, 6),
            "uncorrelated_catalysis_impossible_by_S_inf": bool(sinf_out < sinf_in),
            "S_1_rho_A": round(s1_in, 6),
            "S_1_sigma_A": round(s1_out, 6),
            "ryu_takayanagi_S_1_increased": bool(s1_out > s1_in),
            "silent_mutual_info_I_A_C_bits": round(mutual_info_ac, 6),
        },
    }


# ============================================================================
# Part 3: Type 3 [[5,1,3]] HaPPY Holographic Perfect Tensor as Logical Catalyst
# ============================================================================

def pauli_string_matrix(label: str) -> np.ndarray:
    mp = {"I": I2, "X": X2, "Y": Y2, "Z": Z2}
    mat = np.array([[1.0]], dtype=np.complex128)
    for ch in label:
        mat = np.kron(mat, mp[ch])
    return mat


def reduced_density_matrix(state: np.ndarray, n_q: int, keep: List[int]) -> np.ndarray:
    keep = sorted(keep)
    trace_out = [q for q in range(n_q) if q not in keep]
    psi = state.reshape((2,) * n_q)
    psi = np.transpose(psi, keep + trace_out)
    dim_k = 1 << len(keep)
    dim_t = 1 << len(trace_out)
    mat = psi.reshape(dim_k, dim_t)
    return mat @ mat.conj().T


def run_part3_holographic_513_catalyst(rng: np.random.Generator) -> Dict[str, object]:
    stab_labels = ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]
    stabs = [pauli_string_matrix(s) for s in stab_labels]
    X_L = pauli_string_matrix("XXXXX")
    Z_L = pauli_string_matrix("ZZZZZ")

    # Project onto +1 eigenspace of all 4 stabilizers
    P_code = np.eye(32, dtype=np.complex128)
    for g in stabs:
        P_code = P_code @ (0.5 * (np.eye(32, dtype=np.complex128) + g))

    # Logical |0_L> (+1 of Z_L) and |1_L> (-1 of Z_L)
    P_0L = P_code @ (0.5 * (np.eye(32, dtype=np.complex128) + Z_L))
    vals, vecs = np.linalg.eigh(P_0L)
    ket_0L = vecs[:, np.argmax(vals)]
    ket_0L = ket_0L / np.linalg.norm(ket_0L)
    ket_1L = X_L @ ket_0L
    ket_1L = ket_1L / np.linalg.norm(ket_1L)

    assert abs(np.vdot(ket_0L, ket_1L)) < 1e-13
    for g in stabs:
        assert np.linalg.norm(g @ ket_0L - ket_0L) < 1e-13
        assert np.linalg.norm(g @ ket_1L - ket_1L) < 1e-13

    # Check exact flat holographic Renyi spectrum across ALL 5 one-qubit & 10 two-qubit cuts
    max_1q_rdm_err = 0.0
    max_2q_rdm_err = 0.0
    test_logical = (math.sqrt(0.37) * ket_0L + (math.sqrt(0.63) * 1.0j) * ket_1L)
    for q0 in range(5):
        rdm1 = reduced_density_matrix(test_logical, 5, [q0])
        max_1q_rdm_err = max(max_1q_rdm_err, float(np.linalg.norm(rdm1 - 0.5 * np.eye(2), ord="fro")))
    for q0, q1 in combinations(range(5), 2):
        rdm2 = reduced_density_matrix(test_logical, 5, [q0, q1])
        max_2q_rdm_err = max(max_2q_rdm_err, float(np.linalg.norm(rdm2 - 0.25 * np.eye(4), ord="fro")))
    assert max_1q_rdm_err < 1e-13 and max_2q_rdm_err < 1e-13

    # Build the 16 orthogonal 2D syndrome-sector projectors Pi_s (s in 0..15)
    # Pi_s = prod_{k=0..3} (I + (-1)^{s_k} g_k) / 2
    Pi_syn: List[np.ndarray] = []
    for s in range(16):
        P_s = np.eye(32, dtype=np.complex128)
        for k in range(4):
            sgn = -1.0 if ((s >> k) & 1) else 1.0
            P_s = P_s @ (0.5 * (np.eye(32, dtype=np.complex128) + sgn * stabs[k]))
        Pi_syn.append(P_s)

    # For EVERY ONE of the C(5, 2) = 10 two-qubit boundary cuts (q0, q1):
    # Verify exact 16-syndrome bijection AND run 7-qubit live logical-invariant catalysis
    # (1 clean qubit C + 5-qubit [[5,1,3]] bulk + 1 untouched external bulk reference R
    # maximally/Haar entangled with the encoded bulk logical qubit!).
    cut_results = []
    total_trials = 0
    total_errors = 0

    for q0, q1 in combinations(range(5), 2):
        # Compute syndrome table for all 16 boundary Paulis P_code on (q0, q1)
        # code bits: (x0, z0, x1, z1)
        code_to_syn: Dict[int, int] = {}
        syn_to_code: Dict[int, int] = {}
        for code in range(16):
            x0 = (code >> 0) & 1
            z0 = (code >> 1) & 1
            x1 = (code >> 2) & 1
            z1 = (code >> 3) & 1
            p_vec = apply_controlled_pauli_xz(ket_0L, 5, None, [q0, q1], [x0, x1], [z0, z1], adjoint=False)
            syn = 0
            for k in range(4):
                ov = float(np.vdot(p_vec, stabs[k] @ p_vec).real)
                if ov < 0.0:
                    syn |= (1 << k)
            code_to_syn[code] = syn
            syn_to_code[syn] = code
        assert len(syn_to_code) == 16  # Exact bijection!

        # Run 16 live 7-qubit trials per cut (160 trials total across all 10 cuts!)
        # Qubit 0 = Alice clean C, Qubits 1..5 = [[5,1,3]] bulk, Qubit 6 = external bulk ref R
        n_q = 7
        trials_cut = 16
        cut_errors = 0
        max_prob_err = 0.0
        max_bulk_ref_err = 0.0
        for code in range(trials_cut):
            x_bits = [(code >> b) & 1 for b in range(4)]
            y_bits = rng.integers(0, 2, size=4).tolist()
            # Arbitrary Haar-entangled logical bulk + external reference R state:
            # c00 |0_L>|0_R> + c01 |0_L>|1_R> + c10 |1_L>|0_R> + c11 |1_L>|1_R>
            amps = haar_random_state(rng, 4)
            ket_r0 = np.array([1.0, 0.0], dtype=np.complex128)
            ket_r1 = np.array([0.0, 1.0], dtype=np.complex128)
            psi_bulk_r_in = (
                amps[0] * np.kron(ket_0L, ket_r0)
                + amps[1] * np.kron(ket_0L, ket_r1)
                + amps[2] * np.kron(ket_1L, ket_r0)
                + amps[3] * np.kron(ket_1L, ket_r1)
            )  # 64-dim vector on (bulk 5 qubits, ref R)

            # Initialize |0>_C tensor |psi_bulk_r_in>
            st = np.zeros(128, dtype=np.complex128)
            st[:64] = psi_bulk_r_in
            st = apply_single_qubit_gate(st, n_q, 0, H2)
            # Controlled on C=1, Alice applies boundary Pauli P_x on bulk qubits (1+q0, 1+q1)
            st = apply_controlled_pauli_xz(
                st, n_q, 0, [1 + q0, 1 + q1], [x_bits[0], x_bits[2]], [x_bits[1], x_bits[3]],
                adjoint=False
            )
            # Bob applies coherent stabilizer-syndrome phase unitary U_Bob on the 5 bulk qubits:
            # U_Bob = sum_{s=0..15} (-1)^{IP_4(syn_to_code[s], y)} Pi_s
            U_bob_5q = np.zeros((32, 32), dtype=np.complex128)
            for s in range(16):
                decoded_code = syn_to_code[s]
                d_bits = [(decoded_code >> b) & 1 for b in range(4)]
                sgn = -1.0 if bit_ip(d_bits, y_bits) == 1 else 1.0
                U_bob_5q += sgn * Pi_syn[s]
            # Apply I_C tensor U_bob_5q tensor I_R
            psi_3 = st.reshape(2, 32, 2)
            psi_3 = np.einsum("ab,cbd->cad", U_bob_5q, psi_3)
            st = psi_3.reshape(-1)
            # Alice uncomputes controlled-P_x^dagger on (1+q0, 1+q1), then H(C)
            st = apply_controlled_pauli_xz(
                st, n_q, 0, [1 + q0, 1 + q1], [x_bits[0], x_bits[2]], [x_bits[1], x_bits[3]],
                adjoint=True
            )
            st = apply_single_qubit_gate(st, n_q, 0, H2)

            want = bit_ip(x_bits, y_bits)
            br = st[64:] if want == 1 else st[:64]
            p_want = float(np.vdot(br, br).real)
            bulk_ref_err = float(np.linalg.norm(br - psi_bulk_r_in))
            max_prob_err = max(max_prob_err, abs(1.0 - p_want))
            max_bulk_ref_err = max(max_bulk_ref_err, bulk_ref_err)
            total_trials += 1
            if abs(1.0 - p_want) > 1e-12 or bulk_ref_err > 1e-12:
                cut_errors += 1
                total_errors += 1

        cut_results.append({
            "boundary_cut": [q0, q1],
            "unique_syndromes_out_of_16": len(syn_to_code),
            "trials_7q_with_entangled_bulk_R": trials_cut,
            "errors": cut_errors,
            "max_prob_err": round(max_prob_err, 16),
            "max_bulk_ref_restore_err": round(max_bulk_ref_err, 16),
        })

    return {
        "code": "[[5,1,3]]_HaPPY_perfect_tensor",
        "max_1q_rdm_err_from_I2_over_2": round(max_1q_rdm_err, 16),
        "max_2q_rdm_err_from_I4_over_4": round(max_2q_rdm_err, 16),
        "flat_renyi_entropy_2q_bits": 2.0,
        "all_10_cuts_syndrome_bijection_verified": True,
        "total_7q_logical_invariant_catalysis_trials": total_trials,
        "total_errors": total_errors,
        "cuts": cut_results,
    }


# ============================================================================
# Part 4: Embedded Zero-Mathlib Lean 4.37.1 Verification
# ============================================================================

def run_part4_lean() -> Dict[str, object]:
    raw = LEAN_FILE.read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    non_ascii = sum(1 for b in raw if b >= 128)
    lines = raw.decode("utf-8").count("\n")
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(LEAN_BIN), str(LEAN_FILE)],
        capture_output=True,
        text=True,
        check=False,
    )
    dt = time.perf_counter() - t0
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    axiom_lines = [
        ln.strip()
        for ln in combined.splitlines()
        if ("depends on axioms:" in ln) or ("does not depend on any axioms" in ln)
    ]
    has_sorry = "sorryAx" in combined
    has_warn = ("warning:" in combined.lower()) or ("error:" in combined.lower())
    return {
        "lean_file": str(LEAN_FILE.relative_to(HERE.parents[3])),
        "lean_sha256": sha256,
        "bytes": len(raw),
        "lines": lines,
        "non_ascii_bytes": non_ascii,
        "exit_code": proc.returncode,
        "compile_seconds": round(dt, 3),
        "theorem_count": len(axiom_lines),
        "has_sorryAx": has_sorry,
        "has_warnings_or_errors": has_warn,
        "axioms": axiom_lines,
    }


def main() -> None:
    t0 = time.perf_counter()
    rng = np.random.default_rng(20261226)
    p1 = run_part1_qcspace(rng)
    p2 = run_part2_renyi_and_correlated_catalysis()
    p3 = run_part3_holographic_513_catalyst(rng)
    p4 = run_part4_lean()
    elapsed = round(time.perf_counter() - t0, 3)

    assert p4["exit_code"] == 0, f"Lean failed: {p4}"
    assert p4["theorem_count"] == 10
    assert not p4["has_sorryAx"]
    assert not p4["has_warnings_or_errors"]
    assert p4["non_ascii_bytes"] == 0

    report = {
        "suite": "qcat_v1_holographic_catalysis",
        "research_gate": (
            "diagnostic QCAT_HOLO Wave 1 (qcat_v1) exact qubit catalysis, "
            "QCSPACE > CSPACE Pauli symplectic separation, Jonathan-Plenio Renyi cone, "
            "correlated-catalysis S_1 collapse, and [[5,1,3]] holographic perfect-tensor "
            "logical-invariant catalyst audit; C-Wall 0..4 remain honestly OPEN"
        ),
        "c_wall_status": "OPEN",
        "part1_qcspace_exact_unitary": p1,
        "part2_renyi_cone_and_correlated_catalysis": p2,
        "part3_holographic_513_perfect_tensor_catalyst": p3,
        "part4_lean_4371_verification": p4,
        "elapsed_seconds": elapsed,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(f"QCAT_HOLO Wave 1 PASS in {elapsed}s | Lean 10/10 in {p4['compile_seconds']}s | sha256={p4['lean_sha256'][:16]}")
    print(f"  Part 1 Pauli r=3 c=0 errs: {sum(r['errors'] for r in p1['pauli_symplectic_r3_c0_live'])} | C^kZ errs: {sum(r['errors'] for r in p1['dirty_ancilla_ckz_live'])} | SD errs: {sum(r['r1_errors']+r['r2_errors'] for r in p1['superdense_r1_and_catalytic_r2_live'])}")
    print(f"  Part 2 JP Birkhoff err: {p2['jonathan_plenio_trumping']['explicit_birkhoff_channel_l1_err']} | Correlated C-marginal err: {p2['correlated_catalysis_s1_collapse']['catalyst_marginal_fro_err']} | S_inf: {p2['correlated_catalysis_s1_collapse']['S_inf_rho_A']} -> {p2['correlated_catalysis_s1_collapse']['S_inf_sigma_A']} | S_1: {p2['correlated_catalysis_s1_collapse']['S_1_rho_A']} -> {p2['correlated_catalysis_s1_collapse']['S_1_sigma_A']}")
    print(f"  Part 3 [[5,1,3]] 10-cut 7q bulk+R trials: {p3['total_7q_logical_invariant_catalysis_trials']} | errs: {p3['total_errors']} | 2q RDM err: {p3['max_2q_rdm_err_from_I4_over_4']}")


if __name__ == "__main__":
    main()
