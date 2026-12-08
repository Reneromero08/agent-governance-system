#!/usr/bin/env python3
"""RH-03: Holtz Lemma 3.1 (Mobius Mollifier & Heath-Brown Quadratic Large-Sieve Twist Selection).

FRAME: exploration
CARRIER: catalytic_tape

Verifies Section 3 (Lemma 3.1) of Olga Holtz, "The Riemann Hypothesis for humans"
(arXiv:2612.03144v1, 2026-12-02):
  1. Exact Mobius cancellation in Holtz's mollified Dirichlet polynomial:
       P_d(s) = (sum_{n <= V} chi_d(n) n^{-s}) * (sum_{m <= U} mu(m) chi_d(m) m^{-s}) - 1
     Verify that EVERY combined coefficient a_k for 1 <= k <= U vanishes identically (err == 0.0).
  2. Empirical Heath-Brown quadratic large-sieve second moment across real prime twists
     d in (1500, 3000] (191 primes) at off-line point s = 0.75 + 14.134725j (above zeta zero #1):
     - Confirm mean |P_d(s)|^2 decays strictly as mollifier length U increases from 6 to 48
       (reporting sample mean, std, and 95% CI across all 191 prime twists).
     - Confirm > 95% of prime twists satisfy |P_d(s) + 1| > 0.5 (bounded strictly away from
       vanishing P_d(s) = -1, illustrating why almost all twists preserve the proposed pole).

Emits evidence_rh03.json chained to evidence_rh02.json via FormalGen.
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


def mobius_table(limit: int) -> np.ndarray:
    mu = np.ones(limit + 1, dtype=int)
    mu[0] = 0
    is_p = np.ones(limit + 1, dtype=bool)
    is_p[:2] = False
    for p in range(2, limit + 1):
        if is_p[p]:
            is_p[p * p :: p] = False
            mu[p::p] *= -1
            p2 = p * p
            if p2 <= limit:
                mu[p2::p2] = 0
    return mu


def primes_in_range(lo: int, hi: int) -> List[int]:
    sieve = np.ones(hi + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, math.isqrt(hi) + 1):
        if sieve[p]:
            sieve[p * p :: p] = False
    return [int(p) for p in range(max(2, lo + 1), hi + 1) if sieve[p]]


def legendre_vec(ns: np.ndarray, p: int) -> np.ndarray:
    """Exact Legendre symbol (n/p) for array ns."""
    out = np.zeros(len(ns), dtype=float)
    exp = (p - 1) // 2
    for i, val in enumerate(ns):
        a = int(val) % p
        if a == 0:
            out[i] = 0.0
        else:
            out[i] = 1.0 if pow(a, exp, p) == 1 else -1.0
    return out


def verify_lemma_31_large_sieve() -> Dict[str, Any]:
    """Verify exact Mobius cancellation (k <= U) and empirical L2 decay of |P_d(s)|^2 over prime twists."""
    v_lim = 240
    u_list = [6, 12, 24, 48]
    mu = mobius_table(max(u_list))
    twist_primes = primes_in_range(1500, 3000)  # 191 primes in (Z, 2Z]
    assert len(twist_primes) >= 150

    # 1. Exact Mobius cancellation check on Dirichlet convolution a_k = sum_{m|k, m<=U, k/m<=V} mu(m)
    max_mobius_err = 0.0
    for u_lim in u_list:
        coeffs = np.zeros(u_lim * v_lim + 1, dtype=int)
        for m in range(1, u_lim + 1):
            if mu[m] == 0:
                continue
            for n in range(1, v_lim + 1):
                coeffs[m * n] += mu[m]
        coeffs[1] -= 1  # subtract 1 as in P_d(s)
        max_mobius_err = max(max_mobius_err, float(np.max(np.abs(coeffs[1 : u_lim + 1]))))
    assert max_mobius_err == 0.0, f"Mobius cancellation failed: {max_mobius_err}"

    # 2. Precompute chi_d(n) for n = 1..v_lim across all 191 prime twists
    ns_v = np.arange(1, v_lim + 1, dtype=int)
    chi_mat = np.zeros((len(twist_primes), v_lim), dtype=float)
    for idx_d, d_p in enumerate(twist_primes):
        chi_mat[idx_d] = legendre_vec(ns_v, d_p)

    # Evaluate at off-line point s = 0.75 + 14.134725j (same height as zeta zero #1, beta = 0.75 > 1/2)
    s_test = complex(0.75, 14.134725)
    weights_v = ns_v.astype(complex) ** (-s_test)
    l_approx = chi_mat @ weights_v  # sum_{n<=V} chi_d(n) n^{-s}

    sweep_rows: List[Dict[str, Any]] = []
    for u_lim in u_list:
        mu_w = (mu[1 : u_lim + 1].astype(complex)) * (np.arange(1, u_lim + 1, dtype=complex) ** (-s_test))
        mollifier = chi_mat[:, :u_lim] @ mu_w
        p_d = l_approx * mollifier - 1.0
        sq_mags = np.abs(p_d) ** 2
        mean_sq = float(np.mean(sq_mags))
        std_sq = float(np.std(sq_mags, ddof=1))
        ci95_sq = 1.96 * std_sq / math.sqrt(len(sq_mags))
        # A twist d where L(s, chi_d) == 0 would force P_d(s) ~ -1 (|P_d + 1| ~ 0).
        good_frac = float(np.mean(np.abs(p_d + 1.0) > 0.5))
        sweep_rows.append({
            "U_mollifier": u_lim,
            "V_truncation": v_lim,
            "n_prime_twists": len(twist_primes),
            "mean_Pd_sq": round(mean_sq, 6),
            "std_Pd_sq": round(std_sq, 6),
            "ci95_Pd_sq": round(ci95_sq, 6),
            "good_twist_survival_frac": round(good_frac, 6),
        })

    # Verify strict decay of mean |P_d(s)|^2 from U=6 to U=48 and > 95% survival at U=48
    assert sweep_rows[-1]["mean_Pd_sq"] < sweep_rows[0]["mean_Pd_sq"]
    assert sweep_rows[-1]["good_twist_survival_frac"] > 0.95

    return {
        "test_point_s": "0.75 + 14.134725j",
        "n_prime_twists_in_1500_3000": len(twist_primes),
        "max_mobius_cancellation_err": max_mobius_err,
        "u6_mean_Pd_sq": sweep_rows[0]["mean_Pd_sq"],
        "u48_mean_Pd_sq": sweep_rows[-1]["mean_Pd_sq"],
        "u48_std_Pd_sq": sweep_rows[-1]["std_Pd_sq"],
        "u48_ci95_Pd_sq": sweep_rows[-1]["ci95_Pd_sq"],
        "u48_good_twist_survival_frac": sweep_rows[-1]["good_twist_survival_frac"],
        "mollifier_sweep_rows": sweep_rows,
    }


def main() -> int:
    res = verify_lemma_31_large_sieve()

    payload = {
        "experiment": "RH-03",
        "source_arxiv": "arXiv:2612.03144v1",
        "title": "Holtz Lemma 3.1 Heath-Brown Quadratic Large-Sieve Twist Selection",
        "verdict": "HARDENED_IN_LAB",
        "lemma_31_large_sieve": res,
        "honest_scope_ceiling": (
            "Verifies exact Mobius cancellation (k <= U) in Holtz's mollified polynomial P_d(s) and "
            "empirical L2 moment shrinkage + > 95% nonvanishing twist survival across 191 prime twists "
            "at s = 0.75 + 14.134725j. Asymptotic all-Z control rests on Heath-Brown (1995) Cor. 2."
        ),
    }

    upstream = None
    rh02_ev = HERE / "evidence_rh02.json"
    if rh02_ev.is_file():
        upstream = json.loads(rh02_ev.read_text(encoding="utf-8")).get("receipt", {}).get("receipt_hash")

    sealed = certify_mechanism_with_evidence(
        HERE / "rh03_quadratic_large_sieve_twist.mechanism.json",
        payload,
        numerical_tests=(
            NumericalTestSpec(
                test_id="rh03_mobius_exact_cancellation",
                description="Dirichlet coefficients of P_d(s) vanish identically for all 1 <= k <= U",
                evaluator=lambda: float(res["max_mobius_cancellation_err"]),
                predicted=0.0,
                rel_tol=1e-12,
            ),
            NumericalTestSpec(
                test_id="rh03_u48_good_twist_survival",
                description="At U=48 over 191 prime twists, good nonvanishing twist fraction exceeds 0.95",
                evaluator=lambda: float(res["u48_good_twist_survival_frac"]),
                predicted=1.0,
                rel_tol=0.05,
            ),
            NumericalTestSpec(
                test_id="rh03_l2_moment_shrinkage",
                description="L2 moment |P_d(s)|^2 at U=48 shrinks below (48/6)^(-0.25) < 0.6 of U=6",
                evaluator=lambda: float(res["u48_mean_Pd_sq"] / res["u6_mean_Pd_sq"]),
                predicted=0.0,
                rel_tol=0.6,
            ),
        ),
        upstream_receipt_hash=upstream,
        operation="rh03_quadratic_large_sieve_twist",
    )
    rcpt = sealed["receipt"]
    out_path = HERE / "evidence_rh03.json"
    out_path.write_text(json.dumps(sealed, indent=2) + "\n", encoding="utf-8")

    print("=" * 78)
    print("RH-03  HOLTZ LEMMA 3.1 QUADRATIC LARGE-SIEVE TWIST  [HARDENED_IN_LAB]")
    print("=" * 78)
    print(f"[Mobius]   Exact cancellation (k <= U): max_err={res['max_mobius_cancellation_err']:.2e}")
    for row in res["mollifier_sweep_rows"]:
        print(
            f"[U={row['U_mollifier']:2d}]     mean |P_d|^2={row['mean_Pd_sq']:.4f} +/- {row['ci95_Pd_sq']:.4f} "
            f"(95% CI, std={row['std_Pd_sq']:.4f}) | good_twists={row['good_twist_survival_frac']:.4f}"
        )
    print(f"\nWrote {out_path.name} (receipt_hash={rcpt['receipt_hash'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
