#!/usr/bin/env python3
"""
Experiment V24b - active bifurcation control on the factoring SAT carrier.

V24a killed the literal premise: the fast path is not a 2D sheet, it is a
1D path that bends slightly (dpr 1.0123) while the slow path is dead straight
(dpr 1.000003). Both have k95=1. A "sigma1/sigma2 > 10" trigger therefore
fires on both arms and cannot discriminate.

This experiment keeps the useful part of the idea - detect stagnation, inject
a public kick - and tests three arms against each other:

  baseline : no controller
  rank     : the literal V24 spec. Every `patience` steps, estimate the
             one-step tangent singular ratio by 2-vector subspace iteration.
             If sigma1/sigma2 > tau, inject a random kick orthogonal to the
             current velocity, in the selector simplex.
  defect   : progress-triggered. If the violated-clause count has not
             decreased for `patience` steps, push the phases of the variables
             in the violated clauses toward the polarity those clauses want.
             Both the trigger and the kick are public: violated clauses are
             observable without knowing the answer.

Catalytic integrity: every kick is journaled with its full parameter record.
The journal is the only extra tape the controller needs.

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
REPO = next(p for p in HERE.parents if (p / ".git").exists())
sys.path.insert(0, str(HERE.parent / "v21_multifoliation"))
sys.path.insert(0, str(HERE.parent / "v19_factoring_sat"))

import exp_v21_multifoliation as v21  # noqa: E402
import exp_v19_factoring_sat as v19  # noqa: E402
from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters,
)


def pack(cos, sin, short, long, cw, pw):
    return np.concatenate(
        (cos, sin, short, long, cw.reshape(-1), pw.reshape(-1))
    )


def unpack(vec, n, m):
    i = 0
    cos = vec[i:i + n]; i += n
    sin = vec[i:i + n]; i += n
    short = vec[i:i + m]; i += m
    long = vec[i:i + m]; i += m
    cw = vec[i:i + 3 * m].reshape(m, 3); i += 3 * m
    pw = vec[i:i + 6 * m].reshape(m, 3, 2)
    return cos, sin, short, long, cw, pw


def step_vec(vec, holo, indices, signs, params, h, selector_rate,
             boundary_release_rate, truth_gain, mode):
    n = len(holo.variables)
    m = len(holo.clauses)
    cos, sin, short, long, cw, pw = unpack(vec, n, m)
    cos, sin, short, long, cw, pw = v21.step_arrays(
        holo, cos, sin, short, long, cw, pw, indices, signs,
        params, h, selector_rate, boundary_release_rate, truth_gain, mode,
    )
    return pack(cos, sin, short, long, cw, pw)


def tangent_sigma_ratio(vec, holo, indices, signs, params, h, selector_rate,
                        boundary_release_rate, truth_gain, mode, rng,
                        iters=3, eps=1e-7):
    """Two-vector subspace iteration on the one-step tangent map."""
    n = len(vec)
    v1 = rng.standard_normal(n)
    v1 /= np.linalg.norm(v1)
    v2 = rng.standard_normal(n)
    v2 -= v1 * (v2 @ v1)
    v2 /= np.linalg.norm(v2)
    s1 = s2 = 0.0
    for _ in range(iters):
        w1 = (step_vec(vec + eps * v1, holo, indices, signs, params, h,
                       selector_rate, boundary_release_rate, truth_gain, mode)
              - step_vec(vec, holo, indices, signs, params, h,
                         selector_rate, boundary_release_rate, truth_gain, mode)) / eps
        w2 = (step_vec(vec + eps * v2, holo, indices, signs, params, h,
                       selector_rate, boundary_release_rate, truth_gain, mode)
              - step_vec(vec, holo, indices, signs, params, h,
                         selector_rate, boundary_release_rate, truth_gain, mode)) / eps
        s1 = np.linalg.norm(w1)
        w1 /= max(s1, 1e-300)
        w2 -= w1 * (w2 @ w1)
        s2 = np.linalg.norm(w2)
        if s2 < 1e-300:
            return float("inf")
        w2 /= s2
        v1, v2 = w1, w2
    return float(s1 / s2)


def orthogonal_simplex_kick(cw, pw, rng, strength):
    """Random kick orthogonal to the uniform direction, in the selector simplex."""
    m = cw.shape[0]
    n1 = rng.standard_normal((m, 3))
    n1 -= n1.mean(axis=1, keepdims=True)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-300)
    cw = np.maximum(cw * (1.0 + strength * n1), 1e-12)
    cw /= cw.sum(axis=1, keepdims=True)
    n2 = rng.standard_normal((m, 3, 2))
    n2 -= n2.mean(axis=2, keepdims=True)
    n2 /= np.maximum(np.linalg.norm(n2, axis=2, keepdims=True), 1e-300)
    pw = np.maximum(pw * (1.0 + strength * n2), 1e-12)
    pw /= pw.sum(axis=2, keepdims=True)
    return cw, pw


def defect_phase_kick(cos, sin, indices, signs, violated, kick_scale):
    """Push phases of violated clauses toward the polarity those clauses want.

    Public: `violated` is observable at run time without knowing the answer.
    Sign vote is over the violated clauses only.
    """
    vc = indices[violated]                      # (k, 3)
    vs = signs[violated]                        # (k, 3)
    n = len(cos)
    vote = np.zeros(n)
    weight = np.zeros(n)
    np.add.at(vote, vc.reshape(-1), vs.reshape(-1))
    np.add.at(weight, vc.reshape(-1), 1.0)
    touched = weight > 0
    target = np.where(vote >= 0, 0.0, math.pi)  # desired phase half-plane
    phi = np.arctan2(sin, cos)
    delta = np.arctan2(np.sin(target - phi), np.cos(target - phi))
    delta = np.clip(kick_scale * delta, -kick_scale, kick_scale)
    delta = np.where(touched, delta, 0.0)
    phi = phi + delta
    return np.cos(phi), np.sin(phi), float(np.abs(delta[touched]).sum())


def run_arm(N, holo, pvars, qvars, params, h, selector_rate,
            boundary_release_rate, truth_gain, mode, perturbation,
            max_steps, arm, patience, tau, kick_strength, rng,
            min_gain=1, max_kicks=100000):
    state = v21.public_phase_selector_initial_state(holo, perturbation=perturbation)
    cos, sin, short, long, cw, pw = v21.state_arrays(state)
    var_index, indices, signs = v21.arrays_for(holo)
    n = len(cos)
    m = len(short)
    journal = []
    history = []
    steps = 0
    t0 = time.perf_counter()
    sigma_checks = 0
    sigma_ratios = []
    last_check = -10 ** 9
    for step in range(max_steps + 1):
        live = np.any(signs * cos[indices] > 0.0, axis=1)
        violated = np.flatnonzero(~live)
        n_violated = int(len(violated))
        if n_violated == 0:
            steps = step
            break
        if arm != "baseline" and step > 0 and len(journal) < max_kicks:
            # Windowed stagnation: the slow manifold is a period-2 limit cycle,
            # so comparing against the previous step never triggers. Compare
            # against the value `patience` steps ago instead.
            history.append(n_violated)
            if len(history) > patience:
                history.pop(0)
                reference = history[0]
                stalled = n_violated >= reference - min_gain
                if stalled and step - last_check >= patience:
                    last_check = step
                    fire = False
                    if arm == "rank":
                        vec = pack(cos, sin, short, long, cw, pw)
                        ratio = tangent_sigma_ratio(
                            vec, holo, indices, signs, params, h,
                            selector_rate, boundary_release_rate, truth_gain,
                            mode, rng,
                        )
                        sigma_checks += 1
                        sigma_ratios.append(ratio)
                        fire = ratio > tau
                    else:
                        fire = True
                    if fire:
                        k = len(journal)
                        if arm == "rank":
                            cw, pw = orthogonal_simplex_kick(
                                cw, pw, rng, kick_strength
                            )
                            journal.append({"step": step, "kind": "simplex",
                                            "strength": kick_strength})
                        else:
                            # alternate the push sign so repeated kicks against
                            # a static violated set do not cancel.
                            sign = -1.0 if k % 2 else 1.0
                            cos, sin, moved = defect_phase_kick(
                                cos, sin, indices, signs, violated,
                                sign * kick_strength,
                            )
                            journal.append({"step": step, "kind": "phase",
                                            "scale": sign * kick_strength,
                                            "violated": n_violated,
                                            "moved": moved})
                        history = [n_violated]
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
    tape = int(steps * (2 * n + 11 * m) * 8)
    journal_bytes = int(len(journal) * 16)
    return {
        "N": N, "arm": arm, "steps": int(steps), "converged": bool(ok),
        "p_hat": int(p_hat), "q_hat": int(q_hat),
        "seconds": elapsed,
        "tape_bytes": tape, "journal_bytes": journal_bytes,
        "kicks": len(journal),
        "sigma_checks": sigma_checks,
        "sigma_ratio_median": float(np.median(sigma_ratios)) if sigma_ratios else None,
        "sigma_ratio_max": float(np.max(sigma_ratios)) if sigma_ratios else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=21)
    ap.add_argument("--max-steps", type=int, default=6000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--tau", type=float, default=10.0)
    ap.add_argument("--kick-strength", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print("=" * 104)
    print(f"EXPERIMENT V24b - ACTIVE BIFURCATION CONTROL, N={args.N}")
    print("=" * 104)
    cnf, holo, pvars, qvars = v19.factor_cnf(args.N)
    print(f"  carrier: {len(holo.variables)} variables, {len(holo.clauses)} clauses")
    print(f"  cap: {args.max_steps} steps, seeds: {args.seeds}")
    print(f"  patience: {args.patience}, tau: {args.tau}, "
          f"kick strength: {args.kick_strength}")

    params = SelfOrganizingFlowParameters(
        alpha=10.0, beta=20.0, gamma=0.49, delta=0.1, zeta=0.2,
        long_memory_cap_factor=1.0e4,
    )
    base = dict(
        h=0.005, selector_rate=40.0, boundary_release_rate=20.0,
        truth_gain=4.0, mode="exact_product", perturbation=0.01,
    )
    rows = []
    rng = np.random.default_rng(20261129 + args.N)
    # Clause permutation is a no-op: the derivative sums over clauses with
    # np.add.at, so the flow is exactly order-invariant. The only public seed
    # is the perturbation scalar in (0, 1/4). Vary that instead.
    perturbations = [0.005, 0.01, 0.02, 0.05, 0.1][: args.seeds]
    for seed, pert in enumerate(perturbations):
        for arm in ("baseline", "rank", "defect"):
            r = run_arm(
                args.N, holo, pvars, qvars, params,
                base["h"], base["selector_rate"], base["boundary_release_rate"],
                base["truth_gain"], base["mode"], pert,
                args.max_steps, arm, args.patience, args.tau,
                args.kick_strength, np.random.default_rng(7_000 + seed),
            )
            r["seed"] = seed
            r["perturbation"] = pert
            rows.append(r)
            print(f"  pert {pert:<6} {arm:>8}: steps {r['steps']:>5} "
                  f"ok {str(r['converged']):>5} kicks {r['kicks']:>4} "
                  f"({r['p_hat']},{r['q_hat']}) {r['seconds']:>6.2f}s "
                  f"tape {r['tape_bytes']/1e6:.1f}MB")
            if r["sigma_ratio_median"] is not None:
                print(f"           sigma ratio median {r['sigma_ratio_median']:.3g} "
                      f"max {r['sigma_ratio_max']:.3g}")

    print()
    print(f"  {'arm':>8} {'success':>8} {'min steps':>10} {'mean steps':>11} "
          f"{'kicks':>6} {'tape MB':>8}")
    print("  " + "-" * 58)
    summary = []
    for arm in ("baseline", "rank", "defect"):
        sub = [r for r in rows if r["arm"] == arm]
        ok = [r for r in sub if r["converged"]]
        ms = [r["steps"] for r in ok]
        print(f"  {arm:>8} {len(ok):>3}/{len(sub):<4} "
              f"{(min(ms) if ms else 0):>10} "
              f"{(np.mean(ms) if ms else 0):>11.0f} "
              f"{sum(r['kicks'] for r in sub):>6} "
              f"{sum(r['tape_bytes'] for r in sub)/1e6:>8.1f}")
        summary.append({
            "arm": arm, "k": len(ok), "n": len(sub),
            "min_steps": int(min(ms)) if ms else None,
            "mean_steps": float(np.mean(ms)) if ms else None,
            "kicks": int(sum(r["kicks"] for r in sub)),
            "tape_bytes": int(sum(r["tape_bytes"] for r in sub)),
        })
    out = {"N": args.N, "config": vars(args), "runs": rows}
    path = Path(args.out) if args.out else HERE / f"exp_v24b_N{args.N}.json"
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\n  wrote {path}")


if __name__ == "__main__":
    main()
