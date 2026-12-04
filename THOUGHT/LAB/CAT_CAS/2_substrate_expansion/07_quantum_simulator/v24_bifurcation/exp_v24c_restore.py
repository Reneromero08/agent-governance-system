#!/usr/bin/env python3
"""
Experiment V24c - what actually happens on the hard instance, and whether a
basin-restore controller can keep the good basin.

V24b established three things:

  1. N=21 solves for every perturbation tested (5/5, 314-471 steps). The
     "fast foliation" is a parameter region, not a lucky point.
  2. On N=91 the violated-clause count drops to 20 around step 500 and then
     rises to ~145 and limit-cycles with period 2. The failure is loss of a
     good basin, not a stall.
  3. The literal V24 rank trigger does not discriminate: the one-step tangent
     singular ratio has median exactly 1 (the flow is nearly isometric), so
     "sigma1/sigma2 > 10" almost never fires.

This experiment tests the controller that the actual failure mode calls for:
checkpoint the best state seen, detect regression, restore, and perturb.

Arms:
  baseline        no controller
  restore         on regression, restore best state + gaussian phase noise
  restore_defect  on regression, restore best state + defect-targeted push
  defect          no restore, windowed-stall defect push (V24b control)

NumPy only.
"""
import argparse
import json
import math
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


def defect_push(cos, sin, indices, signs, violated, scale, sign):
    """Push phases of the worst violated clauses toward their wanted polarity."""
    if len(violated) == 0:
        return cos, sin, 0.0
    vc = indices[violated]
    vs = signs[violated]
    n = len(cos)
    vote = np.zeros(n)
    weight = np.zeros(n)
    np.add.at(vote, vc.reshape(-1), vs.reshape(-1))
    np.add.at(weight, vc.reshape(-1), 1.0)
    touched = weight > 0
    target = np.where(vote >= 0, 0.0, math.pi)
    phi = np.arctan2(sin, cos)
    delta = np.arctan2(np.sin(target - phi), np.cos(target - phi))
    delta = np.clip(sign * scale * delta, -scale, scale)
    delta = np.where(touched, delta, 0.0)
    phi = phi + delta
    return np.cos(phi), np.sin(phi), float(np.abs(delta[touched]).sum())


def phase_noise(cos, sin, rng, sigma):
    phi = np.arctan2(sin, cos) + sigma * rng.standard_normal(len(cos))
    return np.cos(phi), np.sin(phi)


def run_arm(N, holo, pvars, qvars, params, h, selector_rate,
            boundary_release_rate, truth_gain, mode, perturbation,
            max_steps, arm, ctrl, rng):
    state = v21.public_phase_selector_initial_state(holo, perturbation=perturbation)
    cos, sin, short, long, cw, pw = v21.state_arrays(state)
    var_index, indices, signs = v21.arrays_for(holo)
    n = len(cos)
    m = len(short)

    best_nv = 10 ** 9
    best = None
    history = []
    journal = []
    steps = 0
    last_check = -10 ** 9
    t0 = time.perf_counter()

    patience = ctrl["patience"]
    for step in range(max_steps + 1):
        live = np.any(signs * cos[indices] > 0.0, axis=1)
        violated = np.flatnonzero(~live)
        nv = int(len(violated))
        if nv == 0:
            steps = step
            break

        if arm != "baseline":
            if nv < best_nv:
                best_nv = nv
                best = (cos.copy(), sin.copy(), short.copy(), long.copy(),
                        cw.copy(), pw.copy())
            history.append(nv)
            if len(history) > patience:
                history.pop(0)

            if arm in ("restore", "restore_defect"):
                regressed = nv >= best_nv + ctrl["regress"]
                if regressed and best is not None and step - last_check >= patience:
                    last_check = step
                    cos, sin, short, long, cw, pw = (a.copy() for a in best)
                    k = len(journal)
                    if arm == "restore":
                        cos, sin = phase_noise(
                            cos, sin, rng, ctrl["sigma"] * (1.0 + 0.1 * k)
                        )
                        journal.append({"step": step, "kind": "restore_noise",
                                        "sigma": ctrl["sigma"], "best_nv": best_nv})
                    else:
                        sign = -1.0 if k % 2 else 1.0
                        cos, sin, moved = defect_push(
                            cos, sin, indices, signs, violated,
                            ctrl["kick_strength"], sign,
                        )
                        journal.append({"step": step, "kind": "restore_defect",
                                        "scale": sign * ctrl["kick_strength"],
                                        "best_nv": best_nv, "moved": moved})
                    history = [best_nv]

            elif arm == "defect":
                if len(history) == patience and nv >= history[0] - ctrl["min_gain"] \
                        and step - last_check >= patience:
                    last_check = step
                    k = len(journal)
                    sign = -1.0 if k % 2 else 1.0
                    cos, sin, moved = defect_push(
                        cos, sin, indices, signs, violated,
                        ctrl["kick_strength"], sign,
                    )
                    journal.append({"step": step, "kind": "defect",
                                    "scale": sign * ctrl["kick_strength"],
                                    "moved": moved})
                    history = [nv]

        if step == max_steps:
            steps = max_steps
            break
        cos, sin, short, long, cw, pw = v21.step_arrays(
            holo, cos, sin, short, long, cw, pw, indices, signs,
            params, h, selector_rate, boundary_release_rate, truth_gain, mode,
        )

    elapsed = time.perf_counter() - t0
    p_hat = sum((1 << i) for i, name in enumerate(pvars)
                if cos[var_index[name]] > 0.0)
    q_hat = sum((1 << i) for i, name in enumerate(qvars)
                if cos[var_index[name]] > 0.0)
    ok = (p_hat * q_hat == N and 1 < p_hat < N and 1 < q_hat < N)
    return {
        "N": N, "arm": arm, "steps": int(steps), "converged": bool(ok),
        "p_hat": int(p_hat), "q_hat": int(q_hat),
        "seconds": elapsed,
        "best_violated": int(best_nv),
        "final_violated": int(nv),
        "kicks": len(journal),
        "tape_bytes": int(steps * (2 * n + 11 * m) * 8),
        "journal_bytes": int(len(journal) * 24),
        "perturbation": perturbation,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=91)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--regress", type=int, default=10)
    ap.add_argument("--sigma", type=float, default=0.1)
    ap.add_argument("--kick-strength", type=float, default=0.1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print("=" * 108)
    print(f"EXPERIMENT V24c - BASIN-RESTORE CONTROL, N={args.N}")
    print("=" * 108)
    cnf, holo, pvars, qvars = v19.factor_cnf(args.N)
    print(f"  carrier {len(holo.variables)} vars / {len(holo.clauses)} clauses, "
          f"cap {args.max_steps}, seeds {args.seeds}")
    print(f"  patience {args.patience}, regress {args.regress}, "
          f"sigma {args.sigma}, kick {args.kick_strength}")

    params = SelfOrganizingFlowParameters(
        alpha=10.0, beta=20.0, gamma=0.49, delta=0.1, zeta=0.2,
        long_memory_cap_factor=1.0e4,
    )
    ctrl = dict(patience=args.patience, regress=args.regress,
                sigma=args.sigma, kick_strength=args.kick_strength,
                min_gain=1)
    arms = ("baseline", "restore", "restore_defect", "defect")
    perts = [0.005, 0.01, 0.02, 0.05][: args.seeds]
    rows = []
    for seed, pert in enumerate(perts):
        for arm in arms:
            r = run_arm(
                args.N, holo, pvars, qvars, params,
                0.005, 40.0, 20.0, 4.0, "exact_product", pert,
                args.max_steps, arm, ctrl, np.random.default_rng(31_000 + seed),
            )
            r["seed"] = seed
            rows.append(r)
            print(f"  pert {pert:<6} {arm:>14}: steps {r['steps']:>5} "
                  f"ok {str(r['converged']):>5} best_nv {r['best_violated']:>4} "
                  f"final_nv {r['final_violated']:>4} kicks {r['kicks']:>4} "
                  f"({r['p_hat']},{r['q_hat']}) {r['seconds']:>5.2f}s")

    print()
    print(f"  {'arm':>14} {'succ':>6} {'min steps':>10} {'best_nv med':>12} "
          f"{'kicks':>6} {'tape MB':>9}")
    print("  " + "-" * 64)
    summary = []
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        ok = [r for r in sub if r["converged"]]
        ms = [r["steps"] for r in ok]
        bnv = [r["best_violated"] for r in sub]
        print(f"  {arm:>14} {len(ok):>3}/{len(sub):<3} "
              f"{(min(ms) if ms else 0):>10} {np.median(bnv):>12.0f} "
              f"{sum(r['kicks'] for r in sub):>6} "
              f"{sum(r['tape_bytes'] for r in sub)/1e6:>9.1f}")
        summary.append({"arm": arm, "k": len(ok), "n": len(sub),
                        "min_steps": int(min(ms)) if ms else None,
                        "median_best_violated": float(np.median(bnv)),
                        "kicks": int(sum(r["kicks"] for r in sub))})

    out = {"N": args.N, "config": vars(args), "summary": summary, "runs": rows}
    path = Path(args.out) if args.out else HERE / f"exp_v24c_N{args.N}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\n  wrote {path}")


if __name__ == "__main__":
    main()
