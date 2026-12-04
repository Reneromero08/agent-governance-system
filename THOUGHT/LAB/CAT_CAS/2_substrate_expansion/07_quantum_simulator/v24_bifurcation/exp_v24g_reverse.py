#!/usr/bin/env python3
"""
Experiment V24g - catalytic integrity of the controlled trajectory.

The controller is only catalytic if the whole controlled run can be reversed
exactly and the borrowed resource restored. The controller's only extra tape is
one delta vector per kick (n floats), not the trajectory.

Forward:  run the flow with defect kicks every `patience` steps, journaling the
          exact per-variable delta applied at each kick.
Reverse:  apply the inverse kick, then integrate one step with -h, walking the
          journal backwards.
Measure:  max |final - initial| over the full state, and the controller tape.

NumPy only.
"""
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


def delta_for(cos, sin, indices, signs, violated, scale, sign):
    vc = indices[violated]
    vs = signs[violated]
    n = len(cos)
    vote = np.zeros(n)
    weight = np.zeros(n)
    np.add.at(vote, vc.reshape(-1), vs.reshape(-1))
    np.add.at(weight, vc.reshape(-1), 1.0)
    touched = weight > 0
    target = np.where(vote >= 0, 0.0, np.pi)
    phi = np.arctan2(sin, cos)
    d = np.arctan2(np.sin(target - phi), np.cos(target - phi))
    d = np.clip(sign * scale * d, -scale, scale)
    return np.where(touched, d, 0.0)


def apply_delta(cos, sin, delta):
    phi = np.arctan2(sin, cos) + delta
    return np.cos(phi), np.sin(phi)


def main():
    N = 21
    steps = 240
    patience = 40
    scale = 0.1
    cnf, holo, pvars, qvars = v19.factor_cnf(N)
    params = SelfOrganizingFlowParameters(
        alpha=10.0, beta=20.0, gamma=0.49, delta=0.1, zeta=0.2,
        long_memory_cap_factor=1.0e4,
    )
    var_index, indices, signs = v21.arrays_for(holo)
    state = v21.public_phase_selector_initial_state(holo, perturbation=0.01)
    cos, sin, short, long, cw, pw = v21.state_arrays(state)
    start = [a.copy() for a in (cos, sin, short, long, cw, pw)]

    journal = []
    for step in range(steps):
        violated = np.flatnonzero(
            ~np.any(signs * cos[indices] > 0.0, axis=1)
        )
        if step % patience == patience - 1 and len(violated) > 0:
            d = delta_for(cos, sin, indices, signs, violated, scale,
                          -1.0 if len(journal) % 2 else 1.0)
            if np.any(d != 0.0):
                journal.append((step, d.copy()))
                cos, sin = apply_delta(cos, sin, d)
        cos, sin, short, long, cw, pw = v21.step_arrays(
            holo, cos, sin, short, long, cw, pw, indices, signs,
            params, 0.005, 40.0, 20.0, 4.0, "exact_product",
        )

    # reverse
    cos, sin, short, long, cw, pw = (
        cos.copy(), sin.copy(), short.copy(), long.copy(), cw.copy(), pw.copy()
    )
    for step in range(steps - 1, -1, -1):
        cos, sin, short, long, cw, pw = v21.step_arrays(
            holo, cos, sin, short, long, cw, pw, indices, signs,
            params, -0.005, 40.0, 20.0, 4.0, "exact_product",
        )
        if journal and journal[-1][0] == step:
            _, d = journal.pop()
            cos, sin = apply_delta(cos, sin, -d)

    errs = [float(np.max(np.abs(a - b)))
            for a, b in zip((cos, sin, short, long, cw, pw), start)]
    total = float(np.max(errs))
    n = len(start[0])
    print("=" * 96)
    print("EXPERIMENT V24g - CATALYTIC REVERSIBILITY OF THE CONTROLLED RUN")
    print("=" * 96)
    print(f"  N={N}, forward steps={steps}, kicks={len(journal) if journal else 'consumed'}")
    print(f"  per-component max restoration error:")
    for name, e in zip(("cos", "sin", "short", "long", "cw", "pw"), errs):
        print(f"    {name:>6}: {e:.3e}")
    print(f"  total max restoration error: {total:.3e}")
    print(f"  controller tape per kick: {n * 8} bytes (one delta vector)")
    out = {"N": N, "steps": steps, "patience": patience,
           "kicks": steps // patience,
           "max_error": total, "component_errors": errs,
           "controller_bytes_per_kick": n * 8}
    with open(HERE / "exp_v24g_reverse_results.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
