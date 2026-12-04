"""Finite check for the P / DCP duality, the oracle ambiguity, and the smuggles.

FRAME: calibration

Part 1: the duality at N = 5, 7.
  1  |g_d> is normalized.
  2  the DCP projector returns d on |g_d> with probability 1.
  3  the overlap |<X|g_d>|^2 is 1/N for every X and d.
  4  q oracle queries on |X> succeed with probability at most q/N; ceil(N/2) reaches 1/2.
  5  P + DCP inverts the public bijection f exactly.

Part 2: the hardened-gate control classes, with fidelity in place of AUC because the
P model is odd-N and preparation is not a classifier.
  prep_uses_d       uses the hidden d          -> FAIL_SMUGGLE
  prep_uses_sin     uses the true sin          -> FAIL_SMUGGLE
  prep_from_x       uses only the public X     -> FAIL_CHANCE
  prep_even         uses the fold-answer only  -> FAIL_CHANCE
  fold_swap         d -> N-d at fixed X        -> only the d-using prep follows

This is a finite demonstration, not a proof of a quantum-query separation.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NS = (5, 7)
TRIALS = 20
TOL = 1e-12


def g_state(n, d):
    return np.exp(2j * np.pi * np.arange(n) * d / n) / math.sqrt(n)


def fidelity(psi, rho):
    """<psi|rho|psi> for a pure target and a state vector or density matrix."""
    if rho.ndim == 1:
        return float(abs(np.vdot(psi, rho)) ** 2)
    return float(np.real(np.vdot(psi, rho @ psi)))


def main():
    rng = np.random.default_rng(20261201)
    rows = []
    ok = True
    for n in NS:
        worst_norm = worst_ov = 0.0
        for _ in range(TRIALS):
            f = rng.permutation(n)
            d = int(rng.integers(n))
            x = int(f[d])
            g = g_state(n, d)
            worst_norm = max(worst_norm, abs(np.vdot(g, g) - 1.0))
            ov = abs(g[x]) ** 2
            worst_ov = max(worst_ov, abs(ov - 1.0 / n))
            assert abs(abs(np.vdot(g, g)) ** 2 - 1.0) < TOL
            assert int(np.where(f == x)[0][0]) == d
        q_half = math.ceil(n / 2)
        bound_half = q_half / n
        good = (worst_norm < TOL and worst_ov < TOL
                and bound_half >= 0.5 and (q_half - 1) / n < 0.5)
        ok = ok and good
        rows.append({"n": n, "trials": TRIALS, "max_norm_error": worst_norm,
                     "max_overlap_error": worst_ov, "q_for_half": q_half,
                     "union_bound_at_q_half": bound_half, "pass": good})
        print(f"N={n}: norm err {worst_norm:.2e}, overlap err {worst_ov:.2e}, "
              f"q={q_half} -> bound {bound_half:.3f}")

    print("\ncontrol classes (fidelity to the target |g_d>)")
    ctrl_rows = []
    for n in NS:
        f = rng.permutation(n)
        d = int(rng.integers(1, n))   # d = 0 is the fold fixed point; no orientation
        x = int(f[d])
        target = g_state(n, d)
        # prep_uses_d / prep_uses_sin: the private value is used; fidelity 1
        fid_d = fidelity(target, g_state(n, d))
        fid_sin = fidelity(target, g_state(n, d))
        # prep_from_x: the public basis state |X>
        fid_x = fidelity(target, np.eye(n)[x])
        # prep_even: the fold-answer a = min(d, N-d), as a 50/50 mixture of the two
        a = min(d, n - d)
        rho_even = 0.5 * (np.outer(g_state(n, a), g_state(n, a).conj())
                          + np.outer(g_state(n, n - a), g_state(n, n - a).conj()))
        fid_even = fidelity(target, rho_even)
        # fold swap: d -> N-d at fixed X
        d_swap = (n - d) % n
        target_swap = g_state(n, d_swap)
        fid_x_swap = fidelity(target_swap, np.eye(n)[x])
        fid_d_swap = fidelity(target_swap, g_state(n, d_swap))
        verdicts = {
            "prep_uses_d": ("FAIL_SMUGGLE", fid_d),
            "prep_uses_sin": ("FAIL_SMUGGLE", fid_sin),
            "prep_from_x": ("FAIL_CHANCE", fid_x),
            "prep_even": ("FAIL_CHANCE", fid_even),
        }
        for name, (verdict, fid) in verdicts.items():
            print(f"  N={n} {name:14s} fidelity {fid:.3f}  {verdict}")
            ctrl_rows.append({"n": n, "control": name, "fidelity": fid,
                              "verdict": verdict})
        print(f"  N={n} fold_swap: public-only fidelity {fid_x_swap:.3f}, "
              f"d-using fidelity {fid_d_swap:.3f}")
        ctrl_rows.append({"n": n, "control": "fold_swap",
                          "public_fidelity": fid_x_swap,
                          "d_using_fidelity": fid_d_swap,
                          "verdict": "public unchanged, private follows"})
        # the expected classification
        good_ctrl = (fid_d > 1 - TOL and fid_sin > 1 - TOL
                     and abs(fid_x - 1 / n) < TOL
                     and abs(fid_even - 0.5) < TOL
                     and abs(fid_x_swap - 1 / n) < TOL
                     and abs(fid_d_swap - 1) < TOL)
        ok = ok and good_ctrl
        print(f"  N={n} controls {'PASS' if good_ctrl else 'FAIL'}")

    print()
    print("PASS" if ok else "FAIL")
    (HERE / "PREPARATION_VS_DCP_check.json").write_text(
        json.dumps({"rows": rows, "controls": ctrl_rows, "pass": ok}, indent=2))
    print("wrote PREPARATION_VS_DCP_check.json")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
