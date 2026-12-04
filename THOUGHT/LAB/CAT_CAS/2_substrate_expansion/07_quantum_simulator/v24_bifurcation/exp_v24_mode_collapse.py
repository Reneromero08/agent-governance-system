#!/usr/bin/env python3
"""
Experiment V24a — does the fast trajectory actually have a second mode?

V23 measured the whole-trajectory rank: fast k95=2, slow k95=1. The slow
trajectory was sampled every 10 steps, so the comparison was not clean.

This diagnostic records both trajectories at the same sampling rate and
computes a sliding-window participation dimension. If the fast path has a
persistent second mode and the slow path collapses to one, the V24 controller
premise is supported. If the distributions overlap, the premise fails.

NumPy only.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / ".git").exists())
sys.path.insert(0, str(HERE.parent / "v21_multifoliation"))
sys.path.insert(0, str(HERE.parent / "v19_factoring_sat"))
sys.path.insert(0, str(HERE.parent / "v23_arithmetic_rank"))

import exp_v21_multifoliation as v21  # noqa: E402
import exp_v19_factoring_sat as v19  # noqa: E402
import exp_v23_arithmetic_rank as v23  # noqa: E402
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters,
)


def window_metrics(X, W=20, stride=10):
    X = np.asarray(X, dtype=float)
    rows = []
    for start in range(0, max(1, len(X) - W + 1), stride):
        block = X[start:start + W]
        if len(block) < 3:
            continue
        block = block - block.mean(axis=0)
        s = np.linalg.svd(block, compute_uv=False)
        p = s * s
        total = p.sum()
        if total <= 0:
            continue
        p = p / total
        dpr = float(1.0 / np.sum(p * p))
        cum = np.cumsum(p)
        k95 = int(np.searchsorted(cum, 0.95) + 1)
        rows.append({"start": start, "top1": float(p[0]), "dpr": dpr,
                     "k95": k95})
    return rows


def summarize(rows):
    if not rows:
        return {}
    return {
        "n": len(rows),
        "top1_min": float(min(r["top1"] for r in rows)),
        "top1_median": float(np.median([r["top1"] for r in rows])),
        "top1_max": float(max(r["top1"] for r in rows)),
        "dpr_min": float(min(r["dpr"] for r in rows)),
        "dpr_median": float(np.median([r["dpr"] for r in rows])),
        "dpr_max": float(max(r["dpr"] for r in rows)),
        "k95_median": float(np.median([r["k95"] for r in rows])),
    }


def main():
    print("=" * 104)
    print("EXPERIMENT V24a — WINDOWED MODE-COLLAPSE DIAGNOSTIC")
    print("=" * 104)
    rng = np.random.default_rng(20261129)
    cnf, holo, pvars, qvars = v19.factor_cnf(21)
    fast = v23.find_fast(holo, pvars, qvars, rng, tries=20)
    if fast is None:
        print("  no fast foliation found")
        return
    perm, fast_steps, holo_fast = fast
    print(f"  fast foliation: {fast_steps} steps")
    fast_run = v23.record(
        holo_fast, pvars, qvars, v23.best_params(),
        h=0.005, selector_rate=40.0, boundary_release_rate=20.0,
        truth_gain=4.0, mode="exact_product", perturbation=0.01,
        max_steps=fast_steps, sample_every=1,
    )
    print(f"  fast recorded: T={len(fast_run['snapshots'])}, "
          f"witness=({fast_run['p_hat']},{fast_run['q_hat']}), "
          f"ok={fast_run['factor_ok']}")

    slow_params = SelfOrganizingFlowParameters(
        alpha=2.5, beta=40.0, gamma=0.25, delta=0.02, zeta=0.0,
        long_memory_cap_factor=1.0e6,
    )
    slow_run = v23.record(
        holo, pvars, qvars, slow_params,
        h=0.001, selector_rate=20.0, boundary_release_rate=10.0,
        truth_gain=2.0, mode="selector_min", perturbation=0.02,
        max_steps=1000, sample_every=1,
    )
    print(f"  slow recorded: T={len(slow_run['snapshots'])}, "
          f"witness=({slow_run['p_hat']},{slow_run['q_hat']}), "
          f"ok={slow_run['factor_ok']}")

    fast_rows = window_metrics(fast_run["snapshots"], W=20, stride=10)
    slow_rows = window_metrics(slow_run["snapshots"], W=20, stride=10)
    fs = summarize(fast_rows)
    ss = summarize(slow_rows)
    print(f"\n  fast windows: {fs}")
    print(f"  slow windows: {ss}")

    out = {"fast": fs, "slow": ss,
           "fast_windows": fast_rows, "slow_windows": slow_rows}
    with open(HERE / "exp_v24_mode_collapse_results.json", "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("V24a VERDICT")
    print("=" * 104)
    print("  - if the fast dpr_median is clearly above the slow dpr_median,")
    print("    the fast path has a persistent second mode and the controller")
    print("    premise is supported.")
    print("  - if the distributions overlap, the whole-trajectory rank")
    print("    difference was a sampling artifact and the controller premise")
    print("    is not supported.")


if __name__ == "__main__":
    main()
