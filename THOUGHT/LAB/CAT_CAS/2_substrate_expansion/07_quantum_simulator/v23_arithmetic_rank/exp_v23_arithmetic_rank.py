#!/usr/bin/env python3
"""
Experiment V23 — arithmetic features and fast-trajectory rank.

Two questions:
  1. Do arithmetic features (r_p, r_q, r, r/N, divisor count, continued
     fraction of a/N) predict the fast foliation across N?
  2. Is the N=21 fast trajectory low-rank? If yes, the fast path can be
     stored/compressed; if no, it is a chaotic coincidence.

The arithmetic features are constant within an N. They can select a
cross-N foliation class, but not a foliation of the same formula. The
within-N selector question was already answered negatively by V22.

NumPy only.
"""
import json
import math
import sys
from pathlib import Path
from fractions import Fraction

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / ".git").exists())
sys.path.insert(0, str(HERE.parent / "v21_multifoliation"))
sys.path.insert(0, str(HERE.parent / "v19_factoring_sat"))

import exp_v21_multifoliation as v21  # noqa: E402
import exp_v19_factoring_sat as v19  # noqa: E402
from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters,
)


def factor_small(n):
    f = {}
    d = 2
    while d * d <= n:
        while n % d == 0:
            f[d] = f.get(d, 0) + 1
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        f[n] = f.get(n, 0) + 1
    return f


def order(a, p):
    o = p - 1
    for q, e in factor_small(p - 1).items():
        for _ in range(e):
            if o % q == 0 and pow(a, o // q, p) == 1:
                o //= q
            else:
                break
    return o


def arithmetic_features(N, a=2):
    p = next(d for d in range(3, int(math.isqrt(N)) + 1) if N % d == 0)
    q = N // p
    rp, rq = order(a, p), order(a, q)
    r = rp * rq // math.gcd(rp, rq)
    cf = Fraction(a, N)
    terms = []
    x, y = a, N
    for _ in range(6):
        t = x // y
        terms.append(int(t))
        x, y = y, x - t * y
        if y == 0:
            break
    divs = 0
    for d in range(1, int(math.isqrt(N)) + 1):
        if N % d == 0:
            divs += 1 if d * d == N else 2
    return {
        "N": N, "p": p, "q": q, "a": a,
        "r_p": rp, "r_q": rq, "r": r,
        "r_over_N": r / N, "r_p_over_p": rp / p, "r_q_over_q": rq / q,
        "divisors": divs,
        "cf_terms": terms,
    }


def best_params():
    return SelfOrganizingFlowParameters(
        alpha=10.0, beta=20.0, gamma=0.49, delta=0.1, zeta=0.2,
        long_memory_cap_factor=1.0e4,
    )


def find_fast(holo, pvars, qvars, rng, tries=20):
    best = None
    for i in range(tries):
        perm = rng.permutation(len(holo.clauses))
        holo_i = ConstraintHolo.build(
            holo.variables, tuple(holo.clauses[j] for j in perm)
        )
        r = v21.run_foliation(
            holo_i, pvars, qvars, best_params(),
            h=0.005, selector_rate=40.0, boundary_release_rate=20.0,
            truth_gain=4.0, gradient_mode="exact_product",
            perturbation=0.01, max_steps=10000,
        )
        ok = (
            r["p_hat"] is not None and r["q_hat"] is not None
            and r["p_hat"] * r["q_hat"] == 21
            and 1 < r["p_hat"] < 21 and 1 < r["q_hat"] < 21
        )
        if ok and (best is None or r["steps"] < best[1]):
            best = (perm, r["steps"], holo_i)
    return best


def record(holo, pvars, qvars, params, h, selector_rate,
           boundary_release_rate, truth_gain, mode, perturbation,
           max_steps, sample_every=1):
    state = v21.public_phase_selector_initial_state(holo, perturbation=perturbation)
    cos, sin, short, long, cw, pw = v21.state_arrays(state)
    var_index, indices, signs = v21.arrays_for(holo)
    n = len(cos); m = len(short)
    snaps = []
    stamps = []
    for step in range(max_steps + 1):
        live = np.any(signs * cos[indices] > 0.0, axis=1)
        if np.all(live):
            break
        if step % sample_every == 0:
            snaps.append(np.concatenate((cos, sin, short, long,
                                         cw.reshape(-1), pw.reshape(-1))))
            stamps.append(step)
        if step == max_steps:
            break
        cos, sin, short, long, cw, pw = v21.step_arrays(
            holo, cos, sin, short, long, cw, pw, indices, signs,
            params, h, selector_rate, boundary_release_rate, truth_gain, mode,
        )
    p_hat = sum((1 << i) for i, name in enumerate(pvars)
                if cos[var_index[name]] > 0.0)
    q_hat = sum((1 << i) for i, name in enumerate(qvars)
                if cos[var_index[name]] > 0.0)
    return {
        "steps": step, "snapshots": np.asarray(snaps),
        "stamps": stamps, "p_hat": int(p_hat), "q_hat": int(q_hat),
        "factor_ok": bool(p_hat * q_hat == 21 and 1 < p_hat < 21 and 1 < q_hat < 21),
    }


def rank_summary(X):
    X = np.asarray(X, dtype=float)
    if len(X) < 2:
        return {"T": len(X), "D": X.shape[1], "D_pr": 0.0, "k95": 0, "top1": 0.0}
    Xc = X - X.mean(axis=0)
    s = np.linalg.svd(Xc, compute_uv=False)
    energy = s * s
    total = energy.sum()
    if total <= 0:
        return {"T": len(X), "D": X.shape[1], "D_pr": 0.0, "k95": 0, "top1": 0.0}
    p = energy / total
    dpr = float(1.0 / np.sum(p * p))
    cum = np.cumsum(p)
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    return {"T": len(X), "D": X.shape[1], "D_pr": dpr, "k95": k95,
            "top1": float(p[0])}


def main():
    print("=" * 104)
    print("EXPERIMENT V23 — ARITHMETIC FEATURES AND FAST-TRAJECTORY RANK")
    print("=" * 104)
    features = [arithmetic_features(N) for N in (21, 35, 55, 77, 91)]
    print(f"  {'N':>4} {'p':>3} {'q':>3} {'r_p':>5} {'r_q':>5} {'r':>5} "
          f"{'r/N':>7} {'r_p/p':>7} {'r_q/q':>7} {'div':>4} {'cf':>20}")
    print("  " + "-" * 82)
    for f in features:
        print(f"  {f['N']:>4} {f['p']:>3} {f['q']:>3} {f['r_p']:>5} "
              f"{f['r_q']:>5} {f['r']:>5} {f['r_over_N']:>7.3f} "
              f"{f['r_p_over_p']:>7.3f} {f['r_q_over_q']:>7.3f} "
              f"{f['divisors']:>4} {str(f['cf_terms']):>20}")

    rng = np.random.default_rng(20261129)
    cnf, holo, pvars, qvars = v19.factor_cnf(21)
    fast = find_fast(holo, pvars, qvars, rng, tries=20)
    print(f"\n  fast search: {fast[1] if fast else 'no success'} steps")
    if fast is None:
        print("  no fast foliation found in 20 permutations")
        return
    perm, fast_steps, holo_fast = fast
    fast_run = record(
        holo_fast, pvars, qvars, best_params(),
        h=0.005, selector_rate=40.0, boundary_release_rate=20.0,
        truth_gain=4.0, mode="exact_product", perturbation=0.01,
        max_steps=fast_steps, sample_every=1,
    )
    fast_rank = rank_summary(fast_run["snapshots"])
    print(f"  fast: steps={fast_run['steps']} witness=({fast_run['p_hat']},"
          f"{fast_run['q_hat']}) factor_ok={fast_run['factor_ok']}")
    print(f"    T={fast_rank['T']} D={fast_rank['D']} "
          f"D_pr={fast_rank['D_pr']:.1f} k95={fast_rank['k95']} "
          f"top1={fast_rank['top1']:.3f}")

    # slow control: a random full foliation, sampled every 10 steps
    slow_params = SelfOrganizingFlowParameters(
        alpha=2.5, beta=40.0, gamma=0.25, delta=0.02, zeta=0.0,
        long_memory_cap_factor=1.0e6,
    )
    slow = record(
        holo, pvars, qvars, slow_params,
        h=0.001, selector_rate=20.0, boundary_release_rate=10.0,
        truth_gain=2.0, mode="selector_min", perturbation=0.02,
        max_steps=10000, sample_every=10,
    )
    slow_rank = rank_summary(slow["snapshots"])
    print(f"  slow: steps={slow['steps']} witness=({slow['p_hat']},"
          f"{slow['q_hat']}) factor_ok={slow['factor_ok']}")
    print(f"    T={slow_rank['T']} D={slow_rank['D']} "
          f"D_pr={slow_rank['D_pr']:.1f} k95={slow_rank['k95']} "
          f"top1={slow_rank['top1']:.3f}")

    out = {
        "arithmetic_features": features,
        "fast": {**{k: v for k, v in fast_run.items() if k != "snapshots"},
                 "rank": fast_rank},
        "slow": {**{k: v for k, v in slow.items() if k != "snapshots"},
                 "rank": slow_rank},
    }
    with open(HERE / "exp_v23_arithmetic_rank_results.json", "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("V23 VERDICT")
    print("=" * 104)
    print("  - arithmetic features are constant within an N; they can select")
    print("    a cross-N foliation class, not a foliation of the same formula.")
    print("  - five N values are too few for a cross-N predictor.")
    print("  - the fast trajectory rank above is the compression test: if k95")
    print("    is small, the fast path is low-rank; if it is comparable to T,")
    print("    the fast path is not compressible.")


if __name__ == "__main__":
    main()
