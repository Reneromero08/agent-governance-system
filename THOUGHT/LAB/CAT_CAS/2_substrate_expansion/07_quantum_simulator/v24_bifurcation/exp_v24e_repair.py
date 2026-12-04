#!/usr/bin/env python3
"""
Experiment V24e - flow + bounded residual repair.

V24c/V24d found the real structure on N=91:

  - the flow drops 476 violated clauses to 4-6 in a few hundred steps,
  - then loses the basin and limit-cycles near 145,
  - a basin-restore controller holds it near the good basin and reaches
    best_nv = 1 of 476.

So the flow is an excellent *near-solver* and a poor *exact solver*. The
residual is a handful of auxiliary gate variables. This experiment closes it
with a bounded discrete repair over the variables that actually appear in the
violated clauses, and counts the repair cost as part of the algorithm.

This is a hybrid: continuous flow for the bulk, bounded combinatorial repair
for the residual. The scaling question is not "does it solve N=91" but "how
does the residual size and the repair cost grow with N".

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


def violated_of(cos, indices, signs):
    live = np.any(signs * cos[indices] > 0.0, axis=1)
    return np.flatnonzero(~live)


def repair(cos, indices, signs, violated, max_unknowns=18, chunk=1 << 14,
           depth=1):
    """Bounded exact repair over the variables in the violated clauses.

    Only clauses that touch the free variables can change, so the search is
    restricted to that sub-formula. Returns (new_cos, unknown_count,
    masks_examined, solved).
    """
    if len(violated) == 0:
        return cos, 0, 0, True
    free = np.unique(indices[violated].reshape(-1))
    # expand by `depth` clause-neighbourhoods: a violated clause is often
    # locked against a neighbour that is currently satisfied, so flipping only
    # its own variables cannot help.
    for _ in range(depth):
        touching = np.isin(indices, free).any(axis=1)
        grown = np.union1d(free, np.unique(indices[touching].reshape(-1)))
        if len(grown) > max_unknowns:
            break
        free = grown
    k = len(free)
    if k > max_unknowns:
        return cos, k, 0, False
    # clauses that can change: any clause touching a free variable
    touch = np.isin(indices, free).any(axis=1)
    sub = np.flatnonzero(touch)
    pos = {int(v): i for i, v in enumerate(free)}
    local = np.vectorize(lambda v: pos.get(int(v), -1))(indices[sub])
    base = signs[sub] * cos[indices[sub]]
    examined = 0
    total = 1 << k
    for start in range(0, total, chunk):
        stop = min(total, start + chunk)
        masks = np.arange(start, stop, dtype=np.int64)[:, None]
        bits = (masks >> np.arange(k, dtype=np.int64)) & 1          # (B, k)
        # (B, k) -> gather per literal
        flip = np.ones((stop - start, local.shape[0], 3))
        valid = local >= 0
        li = np.clip(local, 0, max(k - 1, 0))
        if k:
            b = bits[:, li]                                          # (B, C, 3)
            flip = np.where(valid[None, :, :], 1.0 - 2.0 * b, 1.0)
        live = np.any(base[None, :, :] * flip > 0.0, axis=2)         # (B, C)
        ok = live.all(axis=1)
        examined += stop - start
        if ok.any():
            j = int(np.flatnonzero(ok)[0])
            mask = start + j
            new = cos.copy()
            for i, v in enumerate(free):
                if (mask >> i) & 1:
                    new[v] = -new[v]
            return new, k, examined, True
    return cos, k, examined, False


def run(N, holo, pvars, qvars, params, perturbation, max_steps, near,
        sigma, regress, patience, use_restore, seed):
    rng = np.random.default_rng(seed)
    state = v21.public_phase_selector_initial_state(holo, perturbation=perturbation)
    cos, sin, short, long, cw, pw = v21.state_arrays(state)
    var_index, indices, signs = v21.arrays_for(holo)
    best_nv = 10 ** 9
    best = None
    last_check = -10 ** 9
    steps_to_near = None
    t0 = time.perf_counter()
    steps = max_steps
    for step in range(max_steps + 1):
        violated = violated_of(cos, indices, signs)
        nv = int(len(violated))
        if nv < best_nv:
            best_nv = nv
            best = (cos.copy(), sin.copy(), short.copy(), long.copy(),
                    cw.copy(), pw.copy())
        if nv <= near and steps_to_near is None:
            steps_to_near = step
            # do not break: the flow may still reach nv = 0 on its own.
        if nv == 0:
            if steps_to_near is None:
                steps_to_near = step
            break
        if use_restore and best is not None and nv >= best_nv + regress \
                and step - last_check >= patience:
            last_check = step
            cos, sin, short, long, cw, pw = (a.copy() for a in best)
            cos, sin = phase_noise(cos, sin, rng, sigma)
        if step == max_steps:
            steps = max_steps
            break
        cos, sin, short, long, cw, pw = v21.step_arrays(
            holo, cos, sin, short, long, cw, pw, indices, signs,
            params, 0.005, 40.0, 20.0, 4.0, "exact_product",
        )

    # repair at the best state
    if best is not None:
        cos, sin, short, long, cw, pw = best
    violated = violated_of(cos, indices, signs)
    pre_repair = int(len(violated))
    cos_r, k, examined, solved = repair(cos, indices, signs, violated)
    elapsed = time.perf_counter() - t0
    p_hat = sum((1 << i) for i, name in enumerate(pvars)
                if cos_r[var_index[name]] > 0.0)
    q_hat = sum((1 << i) for i, name in enumerate(qvars)
                if cos_r[var_index[name]] > 0.0)
    ok = (p_hat * q_hat == N and 1 < p_hat < N and 1 < q_hat < N)
    return {
        "N": N, "steps_to_near": steps_to_near,
        "best_nv": int(best_nv), "pre_repair_nv": pre_repair,
        "residual_unknowns": int(k), "masks_examined": int(examined),
        "repaired": bool(solved), "factor_ok": bool(ok),
        "p_hat": int(p_hat), "q_hat": int(q_hat),
        "seconds": elapsed,
        "variables": len(holo.variables),
        "clauses": len(holo.clauses),
        "tape_bytes": int((steps_to_near or max_steps)
                          * (2 * len(holo.variables)
                             + 11 * len(holo.clauses)) * 8),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--Ns", default="35,55,77,91")
    ap.add_argument("--max-steps", type=int, default=12000)
    ap.add_argument("--near", type=int, default=6)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--regress", type=int, default=20)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--out", default="exp_v24e_repair_results.json")
    args = ap.parse_args()

    print("=" * 112)
    print("EXPERIMENT V24e - FLOW PLUS BOUNDED RESIDUAL REPAIR")
    print("=" * 112)
    print(f"  near threshold {args.near}, cap {args.max_steps}, "
          f"sigma {args.sigma}, regress {args.regress}, seeds {args.seeds}")
    params = SelfOrganizingFlowParameters(
        alpha=10.0, beta=20.0, gamma=0.49, delta=0.1, zeta=0.2,
        long_memory_cap_factor=1.0e4,
    )
    rows = []
    for N in [int(x) for x in args.Ns.split(",")]:
        cnf, holo, pvars, qvars = v19.factor_cnf(N)
        print(f"\n  N={N}: {len(holo.variables)} vars, {len(holo.clauses)} clauses")
        for restrict in (False, True):
            for seed in range(args.seeds):
                pert = [0.005, 0.02, 0.05][seed % 3]
                r = run(N, holo, pvars, qvars, params, pert, args.max_steps,
                        args.near, args.sigma, args.regress, args.patience,
                        restrict, 31000 + seed)
                r.update({"restore": restrict, "seed": seed,
                          "perturbation": pert})
                rows.append(r)
                print(f"    restore={str(restrict):>5} pert={pert:<6} "
                      f"steps_to_near={str(r['steps_to_near']):>5} "
                      f"best_nv={r['best_nv']:>4} "
                      f"residual_vars={r['residual_unknowns']:>3} "
                      f"masks={r['masks_examined']:>8} "
                      f"repaired={str(r['repaired']):>5} "
                      f"factor={str(r['factor_ok']):>5} "
                      f"({r['p_hat']},{r['q_hat']})")

    print()
    print(f"  {'N':>4} {'restore':>7} {'steps->near':>12} {'best_nv':>7} "
          f"{'resid':>6} {'masks':>9} {'solved':>7}")
    print("  " + "-" * 60)
    for r in rows:
        print(f"  {r['N']:>4} {str(r['restore']):>7} "
              f"{str(r['steps_to_near']):>12} {r['best_nv']:>7} "
              f"{r['residual_unknowns']:>6} {r['masks_examined']:>9} "
              f"{str(r['repaired'] and r['factor_ok']):>7}")

    with open(HERE / args.out, "w") as f:
        json.dump({"config": vars(args), "runs": rows}, f, indent=1)
    print(f"\n  wrote {args.out}")


if __name__ == "__main__":
    main()
