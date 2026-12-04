#!/usr/bin/env python3
"""Run the best V21 foliation on N=35, with clause-order permutations."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v19_factoring_sat"))

import exp_v21_multifoliation as v21  # noqa: E402
import exp_v19_factoring_sat as v19  # noqa: E402
from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters,
)


def main():
    N = 35
    cnf, holo, pvars, qvars = v19.factor_cnf(N)
    print(f"N={N}, variables={len(holo.variables)}, clauses={len(holo.clauses)}")
    params = SelfOrganizingFlowParameters(
        alpha=10.0, beta=20.0, gamma=0.49, delta=0.1, zeta=0.2,
        long_memory_cap_factor=1.0e4,
    )
    rng = np.random.default_rng(20261129)
    out = []
    print(f"  {'i':>3} {'steps':>6} {'s':>7} {'factor':>8}")
    print("  " + "-" * 30)
    for i in range(20):
        if i == 0:
            holo_i = holo
        else:
            perm = rng.permutation(len(holo.clauses))
            holo_i = ConstraintHolo.build(
                holo.variables, tuple(holo.clauses[j] for j in perm)
            )
        r = v21.run_foliation(
            holo_i, pvars, qvars, params,
            h=0.005, selector_rate=40.0, boundary_release_rate=20.0,
            truth_gain=4.0, gradient_mode="exact_product",
            perturbation=0.01, max_steps=10000,
        )
        factor_ok = (
            r["p_hat"] is not None and r["q_hat"] is not None
            and r["p_hat"] * r["q_hat"] == N
            and 1 < r["p_hat"] < N and 1 < r["q_hat"] < N
        )
        r.update({"i": i, "factor_ok": bool(factor_ok)})
        out.append(r)
        print(f"  {i:>3} {r['steps']:>6} {r['seconds']:>7.2f} "
              f"{str(factor_ok):>8}")
    succ = [r for r in out if r["factor_ok"]]
    print(f"\n  successes: {len(succ)}/{len(out)}")
    if succ:
        print(f"  pairs: {sorted({(min(r['p_hat'],r['q_hat']),max(r['p_hat'],r['q_hat'])) for r in succ})}")
        print(f"  min steps: {min(r['steps'] for r in succ)}")
    with open(HERE / "exp_v21_scale35_results.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
