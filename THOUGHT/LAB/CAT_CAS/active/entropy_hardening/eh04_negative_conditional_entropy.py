#!/usr/bin/env python3
"""EH-04: Classical ignorance (S(A|B) >= 0) vs. Quantum boundary entanglement (S(A|B) < 0).

FRAME: exploration
CARRIER: catalytic_tape

Defense target (Empirical Gap 3 & Grok quantum-boundary critique):
  Prove empirically and exactly across finite-dimensional states that:
    1. Classical dirty-tape ensembles (1,000 random joint distributions on A x B)
       strictly obey S_classical(A|B) = H(A, B) - H(B) >= 0 everywhere.
    2. Globally pure, zero-entropy quantum bulk states (S(AB) = 0) across Bell,
       GHZ, maximally entangled |A|=1..4 pairs, and Haar-random pure states
       appear maximally entropic on subsystem boundary A (S(A) > 0) and achieve
       strictly NEGATIVE conditional entropy S(A|B) = S(AB) - S(B) = -S(A) < 0.
    3. Projective measurement on A (E39) destroys negative conditional entropy,
       converting S(A|B) from -|A| to >= 0 while dumping |A| bits into the classical record.

Emits evidence_eh04.json and a verified thought.catalytic_receipt.v1 record.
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


def shannon_bits(p: np.ndarray) -> float:
    nz = p[p > 1e-15]
    return float(-np.sum(nz * np.log2(nz)))


def vn_bits(rho: np.ndarray) -> float:
    vals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    vals = vals[vals > 1e-14]
    return float(-np.sum(vals * np.log2(vals)))


def partial_trace_b(rho: np.ndarray, da: int, db: int) -> np.ndarray:
    return np.einsum("ibjb->ij", rho.reshape(da, db, da, db))


def partial_trace_a(rho: np.ndarray, da: int, db: int) -> np.ndarray:
    return np.einsum("aiaj->ij", rho.reshape(da, db, da, db))


def test_classical_dirty_tapes(rng: np.random.Generator, n_trials: int = 1000) -> Dict[str, Any]:
    cond_vals: List[float] = []
    violations = 0
    for _ in range(n_trials):
        # Random joint classical distribution over 4 x 4 states (2 bits A x 2 bits B)
        raw = rng.exponential(scale=1.0, size=(4, 4))
        p_ab = raw / raw.sum()
        p_b = p_ab.sum(axis=0)
        h_ab = shannon_bits(p_ab.ravel())
        h_b = shannon_bits(p_b)
        h_a_given_b = h_ab - h_b
        cond_vals.append(h_a_given_b)
        if h_a_given_b < -1e-12:
            violations += 1
    arr = np.array(cond_vals, dtype=float)
    min_cond = float(np.min(arr))
    max_cond = float(np.max(arr))
    mean_cond = float(np.mean(arr))
    std_cond = float(np.std(arr, ddof=1))
    ci95_half = 1.96 * std_cond / math.sqrt(n_trials)
    assert violations == 0 and min_cond >= -1e-12
    return {
        "trials": n_trials,
        "mean_S_A_given_B_bits": round(mean_cond, 9),
        "std_S_A_given_B_bits": round(std_cond, 9),
        "ci95_S_A_given_B_bits": [round(mean_cond - ci95_half, 6), round(mean_cond + ci95_half, 6)],
        "min_S_A_given_B_bits": round(max(0.0, min_cond), 9),
        "max_S_A_given_B_bits": round(max_cond, 9),
        "negative_count": violations,
    }


def test_quantum_pure_bulk_boundaries(rng: np.random.Generator) -> Dict[str, Any]:
    max_ent_rows: List[Dict[str, Any]] = []
    # Maximally entangled pairs across |A| = |B| = k in {1, 2, 3, 4} qubits
    for k in (1, 2, 3, 4):
        d = 1 << k
        psi = np.zeros(d * d, dtype=complex)
        for j in range(d):
            psi[j * d + j] = 1.0 / math.sqrt(d)
        rho_ab = np.outer(psi, psi.conj())
        rho_a = partial_trace_b(rho_ab, d, d)
        rho_b = partial_trace_a(rho_ab, d, d)

        s_ab = vn_bits(rho_ab)
        s_a = vn_bits(rho_a)
        s_b = vn_bits(rho_b)
        s_a_given_b = s_ab - s_b
        # Strong subadditivity & Araki-Lieb sanity: |S(A) - S(B)| <= S(AB) <= S(A) + S(B)
        assert abs(s_ab) < 1e-12
        assert abs(s_a - k) < 1e-12 and abs(s_b - k) < 1e-12
        assert abs(s_a_given_b - (-float(k))) < 1e-12

        # Post-measurement E39 ensemble on computational basis of A:
        # rho_post = sum_j (1/d) |j><j|_A x |j><j|_B (classical correlated record!)
        rho_post = np.zeros((d * d, d * d), dtype=complex)
        for j in range(d):
            idx = j * d + j
            rho_post[idx, idx] = 1.0 / d
        s_ab_post = vn_bits(rho_post)
        s_b_post = vn_bits(partial_trace_a(rho_post, d, d))
        s_a_given_b_post = s_ab_post - s_b_post
        assert abs(s_a_given_b_post) < 1e-12  # jumped from -k to 0.0 (classical!)

        max_ent_rows.append({
            "subsystem_qubits": k,
            "S_AB_global_bits": round(s_ab, 9),
            "S_A_boundary_bits": round(s_a, 9),
            "S_A_given_B_pre_bits": round(s_a_given_b, 9),
            "S_A_given_B_post_E39_bits": round(s_a_given_b_post, 9),
            "record_bits_dumped": round(s_ab_post - s_ab, 9),
        })

    # Haar-random pure bulk states on n = 6, 8 qubits (equal bipartition |A| = |B| = n/2)
    haar_rows: List[Dict[str, Any]] = []
    for n_tot in (6, 8):
        k = n_tot // 2
        d = 1 << k
        cond_vals = []
        s_a_vals = []
        for _ in range(25):
            vec = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
            vec /= np.linalg.norm(vec)
            # Compute Schmidt values directly via SVD (exact & fast)
            mat = vec.reshape(d, d)
            svals = np.linalg.svd(mat, compute_uv=False)
            lam = svals ** 2
            s_a = shannon_bits(lam)
            # Pure global state -> S(AB) = 0, S(B) = S(A), so S(A|B) = -S(A)
            s_a_vals.append(s_a)
            cond_vals.append(-s_a)
        mean_sa = float(np.mean(s_a_vals))
        std_sa = float(np.std(s_a_vals, ddof=1))
        ci95_sa = 1.96 * std_sa / math.sqrt(len(s_a_vals))
        mean_cond = float(np.mean(cond_vals))
        # Page's theorem (1993): S_Page(d, d) approx k - 1 / (2 ln 2) ~ k - 0.7213 bits
        page_approx = k - 1.0 / (2.0 * math.log(2.0))
        assert mean_cond < -(k - 1.0), f"Expected near-Page negative cond entropy, got {mean_cond}"
        haar_rows.append({
            "total_qubits": n_tot,
            "boundary_qubits": k,
            "trials": 25,
            "S_AB_global_bits": 0.0,
            "mean_S_A_bits": round(mean_sa, 6),
            "std_S_A_bits": round(std_sa, 6),
            "ci95_S_A_bits": [round(mean_sa - ci95_sa, 6), round(mean_sa + ci95_sa, 6)],
            "page_formula_bits": round(page_approx, 6),
            "mean_S_A_given_B_bits": round(mean_cond, 6),
        })

    return {
        "maximally_entangled_rows": max_ent_rows,
        "haar_random_pure_bulk_rows": haar_rows,
    }


def main() -> int:
    rng = np.random.default_rng(404)
    classical = test_classical_dirty_tapes(rng, n_trials=1000)
    quantum = test_quantum_pure_bulk_boundaries(rng)

    payload = {
        "experiment": "EH-04",
        "title": "Classical Dirty-Tape Ignorance (S(A|B) >= 0) vs. Quantum Entanglement Boundary (S(A|B) < 0)",
        "verdict": "HARDENED_IN_LAB",
        "classical_dirty_tapes": classical,
        "quantum_pure_bulk_boundaries": quantum,
        "summary": (
            "1000/1000 classical dirty-tape distributions satisfy S(A|B) >= 0, whereas pure "
            "zero-entropy quantum bulk states (S(AB)=0) look maximally entropic across subsystem "
            "boundaries (S(A)=|A|) with strictly negative conditional entropy S(A|B) = -|A| < 0, "
            "matching Page's law on Haar-random bulk states and collapsing to >= 0 under E39 "
            "projective measurement."
        ),
    }

    sealed = certify_mechanism_with_evidence(
        HERE / "eh04_entanglement_boundary.mechanism.json",
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="eh04_max_entangled_k4_negative_cond",
                description="Pure |A|=4 maximally entangled bulk yields exact S(A|B)=-4.0 bits",
                evaluator=lambda: float(quantum["maximally_entangled_rows"][-1]["S_A_given_B_pre_bits"]),
                predicted=-4.0,
                rel_tol=1e-9,
            ),
            NumericalTestSpec(
                test_id="eh04_haar_n8_page_match",
                description="Haar-random n=8 pure bulk matches Page negative conditional entropy",
                evaluator=lambda: float(quantum["haar_random_pure_bulk_rows"][-1]["mean_S_A_given_B_bits"]),
                predicted=-float(quantum["haar_random_pure_bulk_rows"][-1]["page_formula_bits"]),
                rel_tol=0.05,
            ),
        ),
        operation="eh04_negative_conditional_entropy",
    )
    rcpt = sealed["receipt"]

    out_path = HERE / "evidence_eh04.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("EH-04  CLASSICAL S(A|B)>=0 vs QUANTUM S(A|B)<0  [VERDICT: HARDENED_IN_LAB]")
    print("=" * 78)
    print(
        f"[Classical] 1000/1000 dirty tapes: mean={classical['mean_S_A_given_B_bits']:.4f} "
        f"std={classical['std_S_A_given_B_bits']:.4f} CI {classical['ci95_S_A_given_B_bits']} "
        f"min={classical['min_S_A_given_B_bits']:.6f} >= 0 (neg={classical['negative_count']})"
    )
    for r in quantum["maximally_entangled_rows"]:
        print(f"[Quantum |A|={r['subsystem_qubits']}] S(AB)={r['S_AB_global_bits']:.1f}, S(A)={r['S_A_boundary_bits']:.1f}, S(A|B)={r['S_A_given_B_pre_bits']:+.1f} -> post-E39={r['S_A_given_B_post_E39_bits']:+.1f} (record={r['record_bits_dumped']:.1f} bits)")
    for r in quantum["haar_random_pure_bulk_rows"]:
        print(
            f"[Haar n={r['total_qubits']}] S(AB)=0.0, mean S(A)={r['mean_S_A_bits']:.4f} "
            f"std={r['std_S_A_bits']:.4f} CI {r['ci95_S_A_bits']} (Page={r['page_formula_bits']:.4f}), "
            f"mean S(A|B)={r['mean_S_A_given_B_bits']:+.4f}"
        )
    print(f"\nWrote {out_path.name} (receipt_hash={rcpt['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
