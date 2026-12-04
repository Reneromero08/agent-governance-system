#!/usr/bin/env python3
"""
Experiment V24d - does the factor readout need full clause satisfaction?

V24c showed the controllers drive the violated-clause count from ~145 down to
4-6 out of 476, but never to 0. If the p/q readout is already correct at
nv = 4, the convergence criterion is stricter than the task and the wall is an
artifact of the stopping rule, not of the search.

This records the factor readout at every new best-violated state, for the
baseline and the restore controller, on N=91 (and optionally others).

NumPy only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v21_multifoliation"))
sys.path.insert(0, str(HERE.parent / "v19_factoring_sat"))

import exp_v21_multifoliation as v21  # noqa: E402
import exp_v19_factoring_sat as v19  # noqa: E402
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters,
)

from exp_v24c_restore import defect_push, phase_noise  # noqa: E402


def readout(cos, var_index, pvars, qvars):
    p = sum((1 << i) for i, name in enumerate(pvars)
            if cos[var_index[name]] > 0.0)
    q = sum((1 << i) for i, name in enumerate(qvars)
            if cos[var_index[name]] > 0.0)
    return int(p), int(q)


def run(N, holo, params, perturbation, max_steps, arm, sigma, regress,
        patience, seed, pvars, qvars):
    rng = np.random.default_rng(seed)
    state = v21.public_phase_selector_initial_state(holo, perturbation=perturbation)
    cos, sin, short, long, cw, pw = v21.state_arrays(state)
    var_index, indices, signs = v21.arrays_for(holo)
    best_nv = 10 ** 9
    best = None
    trace = []
    last_check = -10 ** 9
    hit = None
    for step in range(max_steps + 1):
        live = np.any(signs * cos[indices] > 0.0, axis=1)
        violated = np.flatnonzero(~live)
        nv = int(len(violated))
        if nv < best_nv:
            best_nv = nv
            best = (cos.copy(), sin.copy(), short.copy(), long.copy(),
                    cw.copy(), pw.copy())
            p, q = readout(cos, var_index, pvars, qvars)
            trace.append({"step": step, "nv": nv, "p": p, "q": q,
                          "valid": bool(p * q == N and 1 < p < N and 1 < q < N)})
            if p * q == N and 1 < p < N and 1 < q < N and hit is None:
                hit = {"step": step, "nv": nv, "p": p, "q": q}
        if nv == 0:
            break
        if arm == "restore" and best is not None:
            if nv >= best_nv + regress and step - last_check >= patience:
                last_check = step
                cos, sin, short, long, cw, pw = (a.copy() for a in best)
                cos, sin = phase_noise(cos, sin, rng, sigma)
        if step == max_steps:
            break
        cos, sin, short, long, cw, pw = v21.step_arrays(
            holo, cos, sin, short, long, cw, pw, indices, signs,
            params, 0.005, 40.0, 20.0, 4.0, "exact_product",
        )
    return {"N": N, "arm": arm, "best_nv": best_nv, "hit": hit,
            "trace": trace}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=91)
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--sigma", type=float, default=0.1)
    args = ap.parse_args()
    print("=" * 108)
    print(f"EXPERIMENT V24d - READOUT AT BEST STATE, N={args.N}")
    print("=" * 108)
    cnf, holo, pvars, qvars = v19.factor_cnf(args.N)
    params = SelfOrganizingFlowParameters(
        alpha=10.0, beta=20.0, gamma=0.49, delta=0.1, zeta=0.2,
        long_memory_cap_factor=1.0e4,
    )
    out = []
    for arm in ("baseline", "restore"):
        for pert in (0.005, 0.02):
            r = run(args.N, holo, params, pert, args.max_steps, arm,
                    args.sigma, 10, 40, 31_000, pvars, qvars)
            out.append(r)
            h = r["hit"]
            print(f"  {arm:>8} pert {pert:<6}: best_nv {r['best_nv']:>4}  "
                  f"readout hit: {h if h else 'none'}")
            tail = r["trace"][-6:]
            for t in tail:
                print(f"      step {t['step']:>5} nv {t['nv']:>4} "
                      f"p={t['p']:>3} q={t['q']:>3} valid={t['valid']}")
    with open(HERE / f"exp_v24d_N{args.N}.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\n  wrote exp_v24d_N{args.N}.json")


if __name__ == "__main__":
    main()
