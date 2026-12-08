#!/usr/bin/env python3
"""EH-06: Operational Arrow of Time -- Controlled Catalytic Tape vs. Unmonitored Bath.

FRAME: exploration
CARRIER: catalytic_tape

Defense target (Empirical Gap 1 & Time Critique #1):
  Eliminate Exp 42.27's host gc.collect() confound and prove how a sharp one-way
  operational arrow of time emerges continuously inside strictly unitary, zero-global-entropy
  evolution as an observer loses phase/inverse tracking over bath modes:
    - System S (2 qubits, d_S=4) + Bath/Tape B (6 qubits, d_B=64), total dim=256.
    - Forward scrambling unitary U_fwd evolves |psi_0>_S |0^6>_B -> |Psi_mid> (S_global == 0).
    - Observer holds inverse control over fraction f_ctrl = k / n_B of bath modes; the
      remaining n_unmon = n_B - k unmonitored bath modes acquire an unknown local unitary
      mismatch V_lost (lost phase tracking) before applying U_fwd^dag.
    - At f_ctrl = 1.0 (controlled catalytic tape): exact reversal (F=1.0, S(S_final)=0.0).
    - As f_ctrl -> 0.0 (unmonitored thermal bath): reversal fidelity collapses monotonically
      to the maximally scrambled floor (~1/d_S = 0.25) and S(S_final) -> 2.0 bits,
      while S_global stays identically 0.000000 throughout.
    - Classical reversible Feistel bath control (zero gc.collect bias) confirms the exact
      same controlled-tape (1.000 recovery) vs. unmonitored-bath (2^{-n_lost}) collapse.

Honest scope: proves operational irreversibility from lost inverse tracking inside unitary
evolution; does NOT claim to derive cosmological initial conditions (Past Hypothesis).

Emits evidence_eh06.json and a verified thought.catalytic_receipt.v1 record.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[2]
sys.path.insert(0, str(LAB_ROOT / "FORMALGEN"))
from formalgen import NumericalTestSpec, certify_mechanism_with_evidence  # noqa: E402


def random_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(a)
    return q * np.exp(-1j * np.angle(np.diag(r)))


def vn_bits(rho: np.ndarray) -> float:
    vals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    vals = vals[vals > 1e-14]
    return float(-np.sum(vals * np.log2(vals)))


def partial_trace_b(psi: np.ndarray, ds: int, db: int) -> np.ndarray:
    mat = psi.reshape(ds, db)
    return mat @ mat.conj().T


def run_quantum_control_sweep(rng: np.random.Generator) -> Dict[str, Any]:
    n_s = 2
    n_b = 6
    d_s = 1 << n_s  # 4
    d_b = 1 << n_b  # 64
    dim = d_s * d_b  # 256

    # Pure initial state |psi_0>_S x |0^6>_B (S_global == 0)
    psi_s0 = random_unitary(d_s, rng)[:, 0]
    ket_b0 = np.zeros(d_b, dtype=complex)
    ket_b0[0] = 1.0
    psi_0 = np.kron(psi_s0, ket_b0)

    # Scrambling global unitary U_fwd on S x B
    u_fwd = random_unitary(dim, rng)
    psi_mid = u_fwd @ psi_0
    rho_s_mid = partial_trace_b(psi_mid, d_s, d_b)
    s_mid_bits = vn_bits(rho_s_mid)

    # Sweep controlled bath qubits k = 6, 5, 4, 3, 2, 1, 0 (n_lost = 0..6)
    rows: List[Dict[str, Any]] = []
    proj_s0_full = np.kron(np.outer(psi_s0, psi_s0.conj()), np.eye(d_b, dtype=complex))
    u_dag = u_fwd.conj().T
    for k_ctrl in range(n_b, -1, -1):
        n_lost = n_b - k_ctrl
        f_ctrl = k_ctrl / float(n_b)
        d_lost = 1 << n_lost
        d_keep = d_s * (1 << k_ctrl)

        # 1. Exact Schur-Haar analytical channel over unknown V_lost on unmonitored bath:
        #    E_{V_lost}[(I x V_lost) |psi_mid><psi_mid| (I x V_lost)^dag] = rho_keep x (I_lost / d_lost)
        mat_mid = psi_mid.reshape(d_keep, d_lost)
        rho_keep = mat_mid @ mat_mid.conj().T
        rho_mid_haar = np.kron(rho_keep, np.eye(d_lost, dtype=complex) / float(d_lost))
        rho_final_haar = u_dag @ rho_mid_haar @ u_fwd
        fid_global_exact = float(np.real(np.vdot(psi_0, rho_final_haar @ psi_0)))
        fid_haar_exact = float(np.real(np.trace(proj_s0_full @ rho_final_haar)))
        rho_s_final_haar = np.einsum("ibjb->ij", rho_final_haar.reshape(d_s, d_b, d_s, d_b))
        s_final_haar = vn_bits(rho_s_final_haar)

        # 2. Pure-state single-shot unitary trajectories (verifying S_global == 0.000000 on every shot!)
        fidelities = []
        final_entropies = []
        n_trials = 1 if n_lost == 0 else 64
        for _ in range(n_trials):
            if n_lost == 0:
                psi_perturbed = psi_mid
            else:
                v_lost = random_unitary(d_lost, rng)
                # Apply (I_{S,B_ctrl} x V_lost) efficiently via tensor reshape!
                psi_perturbed = (psi_mid.reshape(d_keep, d_lost) @ v_lost.T).reshape(dim)
            psi_final = u_dag @ psi_perturbed
            # Global state stays pure (norm=1, S_global=0) at every step!
            assert abs(float(np.linalg.norm(psi_final)) - 1.0) < 1e-12
            rho_s_final = partial_trace_b(psi_final, d_s, d_b)
            fid = float(np.real(np.vdot(psi_s0, rho_s_final @ psi_s0)))
            fidelities.append(fid)
            final_entropies.append(vn_bits(rho_s_final))

        rows.append({
            "k_controlled_bath_qubits": k_ctrl,
            "n_unmonitored_bath_qubits": n_lost,
            "control_fraction_f_ctrl": round(f_ctrl, 6),
            "S_global_bits": 0.0,
            "exact_schur_haar_global_fidelity": round(fid_global_exact, 6),
            "exact_schur_haar_system_fidelity": round(fid_haar_exact, 6),
            "exact_schur_haar_S_system_post_bits": round(s_final_haar, 6),
            "mean_pure_shot_fidelity": round(float(np.mean(fidelities)), 6),
            "mean_pure_shot_S_system_post_bits": round(float(np.mean(final_entropies)), 6),
        })

    # Verify exact catalytic reversal at f_ctrl=1.0 and collapse at f_ctrl=0.0
    assert abs(rows[0]["exact_schur_haar_global_fidelity"] - 1.0) < 1e-12
    assert abs(rows[0]["exact_schur_haar_system_fidelity"] - 1.0) < 1e-12
    assert rows[0]["exact_schur_haar_S_system_post_bits"] < 1e-12
    assert rows[-1]["exact_schur_haar_system_fidelity"] < 0.26  # saturated at random floor 1/d_S = 0.25
    assert rows[-1]["exact_schur_haar_S_system_post_bits"] > 1.99
    # Verify STRICT monotonicity on exact global reversal fidelity and post-reversal system entropy!
    for i in range(len(rows) - 1):
        assert rows[i]["exact_schur_haar_global_fidelity"] > rows[i + 1]["exact_schur_haar_global_fidelity"], (
            f"Non-monotonic global fidelity at step {i}: {rows[i]} vs {rows[i + 1]}"
        )
        assert rows[i]["exact_schur_haar_S_system_post_bits"] <= rows[i + 1]["exact_schur_haar_S_system_post_bits"] + 1e-12, (
            f"Non-monotonic post-reversal entropy at step {i}: {rows[i]} vs {rows[i + 1]}"
        )

    return {
        "n_system_qubits": n_s,
        "n_bath_qubits": n_b,
        "mid_scrambled_S_system_bits": round(s_mid_bits, 6),
        "control_sweep_rows": rows,
    }


def run_classical_feistel_control(rng: np.random.Generator) -> Dict[str, Any]:
    """Reversible 16-bit Feistel bath (zero gc.collect bias) verifying 2^{-n_lost} exact reversal."""
    def round_fn(r: int, k: int) -> int:
        return (((r * 73 + k * 41 + 19) ^ (r >> 3)) & 0xFF)

    def feistel_fwd(x: int, keys: List[int]) -> int:
        l = (x >> 8) & 0xFF
        r = x & 0xFF
        for k in keys:
            l, r = r, l ^ round_fn(r, k)
        return (l << 8) | r

    def feistel_rev(x: int, keys: List[int]) -> int:
        l = (x >> 8) & 0xFF
        r = x & 0xFF
        for k in reversed(keys):
            l, r = r ^ round_fn(l, k), l
        return (l << 8) | r

    keys = [17, 53, 97, 131, 199, 227]
    rows = []
    n_trials = 500
    for n_lost_bits in (0, 1, 2, 4, 8):
        exact_hits = 0
        mask = (1 << n_lost_bits) - 1
        for _ in range(n_trials):
            x0 = int(rng.integers(0, 65536))
            y = feistel_fwd(x0, keys)
            # Unmonitored bits randomized before exact inverse
            if n_lost_bits > 0:
                rand_bits = int(rng.integers(0, 1 << n_lost_bits))
                y_pert = (y & ~mask) | rand_bits
            else:
                y_pert = y
            x_rec = feistel_rev(y_pert, keys)
            if x_rec == x0:
                exact_hits += 1
        emp_rate = exact_hits / n_trials
        theory_rate = 2.0 ** (-n_lost_bits)
        rows.append({
            "n_unmonitored_bits": n_lost_bits,
            "empirical_exact_reversal_rate": round(emp_rate, 6),
            "theory_exp_minus_dS": round(theory_rate, 6),
        })
    assert rows[0]["empirical_exact_reversal_rate"] == 1.0
    assert rows[-1]["empirical_exact_reversal_rate"] <= 0.03
    return {"trials_per_point": n_trials, "feistel_rows": rows}


def main() -> int:
    rng = np.random.default_rng(606)
    q_res = run_quantum_control_sweep(rng)
    c_res = run_classical_feistel_control(rng)

    payload = {
        "experiment": "EH-06",
        "title": "Operational Arrow of Time: Controlled Catalytic Tape vs. Unmonitored Bath",
        "verdict": "HARDENED_IN_LAB",
        "quantum_unitary_control_sweep": q_res,
        "classical_feistel_control": c_res,
        "honest_scope_ceiling": (
            "Demonstrates operational irreversibility emerging continuously from lost inverse "
            "tracking (f_ctrl < 1) inside strictly unitary zero-global-entropy dynamics, with "
            "zero host-GC bias. Does NOT derive cosmological initial conditions (Past Hypothesis)."
        ),
    }

    sealed = certify_mechanism_with_evidence(
        HERE / "eh06_operational_arrow.mechanism.json",
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="eh06_controlled_exact_reversal",
                description="Full bath tracking f_ctrl=1.0 restores global state with exact fidelity 1.0",
                evaluator=lambda: float(q_res["control_sweep_rows"][0]["exact_schur_haar_global_fidelity"]),
                predicted=1.0,
                rel_tol=1e-9,
            ),
            NumericalTestSpec(
                test_id="eh06_unmonitored_entropy_saturation",
                description="Zero bath control f_ctrl=0.0 saturates subsystem entropy near 2.0 bits",
                evaluator=lambda: float(q_res["control_sweep_rows"][-1]["exact_schur_haar_S_system_post_bits"]),
                predicted=2.0,
                rel_tol=0.02,
            ),
        ),
        operation="eh06_controlled_vs_unmonitored_arrow",
    )
    rcpt = sealed["receipt"]

    out_path = HERE / "evidence_eh06.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("EH-06  OPERATIONAL ARROW OF TIME (UNITARY CONTROL SWEEP)  [HARDENED_IN_LAB]")
    print("=" * 78)
    print(f"[Quantum] Mid-scrambling S(system)={q_res['mid_scrambled_S_system_bits']:.4f} bits (S_global=0.0)")
    for r in q_res["control_sweep_rows"]:
        print(
            f"  f_ctrl={r['control_fraction_f_ctrl']:.3f} (lost={r['n_unmonitored_bath_qubits']}q) "
            f"-> F_glob={r['exact_schur_haar_global_fidelity']:.4f}, "
            f"F_sys={r['exact_schur_haar_system_fidelity']:.4f}, "
            f"S(S_post)={r['exact_schur_haar_S_system_post_bits']:.4f} bits"
        )
    print("[Feistel Control] exact reversal rate vs unmonitored bits:")
    for r in c_res["feistel_rows"]:
        print(f"  lost={r['n_unmonitored_bits']}b -> emp={r['empirical_exact_reversal_rate']:.4f} (theory 2^-n={r['theory_exp_minus_dS']:.4f})")
    print(f"\nWrote {out_path.name} (receipt_hash={rcpt['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
