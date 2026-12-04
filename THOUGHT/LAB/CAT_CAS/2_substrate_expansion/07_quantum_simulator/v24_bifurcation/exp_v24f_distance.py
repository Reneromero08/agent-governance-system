#!/usr/bin/env python3
"""
Experiment V24f - how far is the near-solution from a real witness?

V24e found that the flow reaches best_nv = 1 of 476 on N=77 and N=91, but the
residual is locked: no flip of the violated clause's one-clause neighbourhood
reaches 0. That leaves two very different explanations:

  (a) the near-solution is a few flips from a true witness, and the local
      repair was just too narrow;
  (b) the near-solution is a false floor: 1 violated clause but far from every
      satisfying assignment.

This solves the CNF exactly with DPLL, builds the true witness sign vector,
and measures the Hamming distance from the near-solution.

NumPy only.
"""
import argparse
import json
import sys
import time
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
from exp_v24c_restore import phase_noise  # noqa: E402


def dpll(clauses, assignment):
    """Minimal DPLL. `clauses` is a list of tuples of (name, positive)."""
    # unit propagation
    changed = True
    while changed:
        changed = False
        for clause in clauses:
            unassigned = []
            sat = False
            for name, pos in clause:
                if name in assignment:
                    if assignment[name] == pos:
                        sat = True
                        break
                else:
                    unassigned.append((name, pos))
            if sat:
                continue
            if not unassigned:
                return None
            if len(unassigned) == 1:
                name, pos = unassigned[0]
                assignment[name] = pos
                changed = True
    # pick a branch variable
    for clause in clauses:
        if any(name not in assignment for name, _ in clause):
            for name, _ in clause:
                if name not in assignment:
                    for value in (True, False):
                        trial = dict(assignment)
                        trial[name] = value
                        got = dpll(clauses, trial)
                        if got is not None:
                            return got
                    return None
    return assignment


def model_for(holo):
    clauses = [tuple((l.variable, l.positive) for l in c.literals)
               for c in holo.clauses]
    return dpll(clauses, {})


def flow_near(holo, params, perturbation, max_steps, sigma, regress,
              patience, seed):
    rng = np.random.default_rng(seed)
    state = v21.public_phase_selector_initial_state(holo, perturbation=perturbation)
    cos, sin, short, long, cw, pw = v21.state_arrays(state)
    var_index, indices, signs = v21.arrays_for(holo)
    best_nv = 10 ** 9
    best_cos = cos.copy()
    last_check = -10 ** 9
    steps = max_steps
    for step in range(max_steps + 1):
        live = np.any(signs * cos[indices] > 0.0, axis=1)
        nv = int((~live).sum())
        if nv < best_nv:
            best_nv = nv
            best_cos = cos.copy()
        if nv == 0:
            steps = step
            break
        if nv >= best_nv + regress and step - last_check >= patience:
            last_check = step
            cos, sin = best_cos.copy(), sin.copy()
            cos, sin = phase_noise(cos, sin, rng, sigma)
            short = short.copy(); long = long.copy()
            cw = cw.copy(); pw = pw.copy()
        if step == max_steps:
            break
        cos, sin, short, long, cw, pw = v21.step_arrays(
            holo, cos, sin, short, long, cw, pw, indices, signs,
            params, 0.005, 40.0, 20.0, 4.0, "exact_product",
        )
    return best_nv, best_cos, steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ns", default="77,91")
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--regress", type=int, default=20)
    ap.add_argument("--out", default="exp_v24f_distance_results.json")
    args = ap.parse_args()
    print("=" * 104)
    print("EXPERIMENT V24f - HAMMING DISTANCE FROM THE NEAR-SOLUTION TO A WITNESS")
    print("=" * 104)
    params = SelfOrganizingFlowParameters(
        alpha=10.0, beta=20.0, gamma=0.49, delta=0.1, zeta=0.2,
        long_memory_cap_factor=1.0e4,
    )
    rows = []
    for N in [int(x) for x in args.Ns.split(",")]:
        cnf, holo, pvars, qvars = v19.factor_cnf(N)
        t0 = time.perf_counter()
        model = model_for(holo)
        if model is None:
            print(f"  N={N}: DPLL found no model (unexpected)")
            continue
        dt = time.perf_counter() - t0
        # verify the model
        bad = 0
        for c in holo.clauses:
            if not any(model[l.variable] == l.positive for l in c.literals):
                bad += 1
        true_sign = np.array([1.0 if model[v] else -1.0
                              for v in holo.variables])
        p_true = sum((1 << i) for i, name in enumerate(pvars)
                     if model[name])
        q_true = sum((1 << i) for i, name in enumerate(qvars)
                     if model[name])
        print(f"\n  N={N}: DPLL {dt:.3f}s, violated in model {bad}, "
              f"model factors ({p_true},{q_true})")
        for pert in (0.005, 0.02):
            nv, cos, steps = flow_near(holo, params, pert, args.max_steps,
                                       args.sigma, args.regress, 40, 31000)
            flow_sign = np.where(cos > 0.0, 1.0, -1.0)
            dist = int((flow_sign != true_sign).sum())
            # restricted to the factor bits only
            var_index = {v: i for i, v in enumerate(holo.variables)}
            pf = [(1 << i) for i, name in enumerate(pvars) if cos[var_index[name]] > 0]
            qf = [(1 << i) for i, name in enumerate(qvars) if cos[var_index[name]] > 0]
            p_hat = sum(pf); q_hat = sum(qf)
            print(f"    pert={pert:<6} best_nv={nv:>3} steps={steps:>5} "
                  f"hamming_to_witness={dist:>3}/{len(holo.variables)} "
                  f"readout=({p_hat},{q_hat})")
            rows.append({"N": N, "perturbation": pert, "best_nv": nv,
                         "steps": steps, "hamming": dist,
                         "n_vars": len(holo.variables),
                         "p_hat": int(p_hat), "q_hat": int(q_hat),
                         "p_true": int(p_true), "q_true": int(q_true),
                         "dpll_seconds": dt})
    with open(HERE / args.out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
