#!/usr/bin/env python3
"""
Experiment V21 — multi-foliation sweep on the N=21 factoring SAT instance.

The V19 phase selector is one foliation: one Euler step, one projection, one
set of memory caps. The Ruliad question is whether a different foliation
reaches the witness faster.

We vectorize the `2n + 11m` phase-selector derivative, validate it against the
reference, and sweep 100 rule variants on the N=21 multiplier 3-CNF:
  - step size h
  - selector rate
  - boundary release rate
  - truth gain
  - alpha, beta, gamma, delta, zeta, long-memory cap factor
  - initial perturbation
  - gradient mode (exact_product / selector_min)
  - clause-order permutation

For each foliation: steps to witness, wall time, tape bytes, p/q witness.
Causal invariance: do successful foliations agree on the factor pair?

NumPy only.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
PKG_PARENT = REPO / "THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier"
sys.path.insert(0, str(PKG_PARENT))
V19_DIR = REPO / "THOUGHT/LAB/CAT_CAS/2_substrate_expansion/07_quantum_simulator/v19_factoring_sat"
sys.path.insert(0, str(V19_DIR))

from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.polynomial_phase_selector_flow import (  # noqa: E402
    polynomial_phase_selector_flow_derivative,
    public_phase_selector_initial_state,
)
from constraint_relational_trace_v1.self_organizing_clause_flow import (  # noqa: E402
    SelfOrganizingFlowParameters,
)
import exp_v19_factoring_sat as v19  # noqa: E402


def arrays_for(holo):
    var_index = {name: i for i, name in enumerate(holo.variables)}
    indices = np.asarray(
        [[var_index[lit.variable] for lit in clause.literals] for clause in holo.clauses],
        dtype=np.int64,
    )
    signs = np.asarray(
        [[1.0 if lit.positive else -1.0 for lit in clause.literals] for clause in holo.clauses],
        dtype=float,
    )
    return var_index, indices, signs


def state_arrays(state):
    n = len(state.phase_cosine)
    m = len(state.short_memory)
    cos = np.asarray(state.phase_cosine, dtype=float)
    sin = np.asarray(state.phase_sine, dtype=float)
    short = np.asarray(state.short_memory, dtype=float)
    long = np.asarray(state.long_memory, dtype=float)
    cw = np.asarray(state.clause_selector, dtype=float).reshape((m, 3))
    pw = np.asarray(
        [tuple(sextuple) for sextuple in state.pair_selector], dtype=float
    ).reshape((m, 3, 2))
    return cos, sin, short, long, cw, pw


def derivative_arrays(holo, cos, sin, short, long, cw, pw, indices, signs,
                      params, selector_rate, boundary_release_rate,
                      truth_gain, gradient_mode):
    n = len(cos)
    m = len(short)
    lc = cos[indices]
    defects = 1.0 - signs * lc
    violation = 0.5 * np.prod(defects, axis=1)

    weighted_cost = np.sum(cw * defects, axis=1)
    mass = np.sum(cw, axis=1)
    dcw = selector_rate * cw * (weighted_cost[:, None] - mass[:, None] * defects)

    costs = np.stack(
        (defects[:, [1, 2]], defects[:, [0, 2]], defects[:, [0, 1]]), axis=1
    )
    pair_weighted_cost = np.sum(pw * costs, axis=2)
    pair_mass = np.sum(pw, axis=2)
    dpw = selector_rate * pw * (
        pair_weighted_cost[:, :, None] - pair_mass[:, :, None] * costs
    )

    if gradient_mode == "exact_product":
        directional = np.stack(
            (defects[:, 1] * defects[:, 2],
             defects[:, 0] * defects[:, 2],
             defects[:, 0] * defects[:, 1]),
            axis=1,
        )
    else:
        directional = pair_weighted_cost

    gradient = 0.5 * signs * directional
    rigidity = 0.5 * (signs - lc) * cw
    force_clause = (
        long[:, None] * short[:, None] * gradient
        + (1.0 + params.zeta * long[:, None]) * (1.0 - short[:, None]) * rigidity
    )
    force = np.zeros(n)
    incident = np.zeros(n)
    np.add.at(force, indices.reshape(-1), force_clause.reshape(-1))
    np.add.at(incident, indices.reshape(-1), np.repeat(violation, 3))

    angular = -sin * force + boundary_release_rate * cos * incident
    dcos = -sin * angular
    dsin = cos * angular
    dshort = params.beta * (violation - params.gamma) * short * (1.0 - short)
    cap = max(1.0, params.long_memory_cap_factor * max(1, m))
    dlong = params.alpha * (violation - params.delta) * long * (1.0 - long / cap)
    return dcos, dsin, dshort, dlong, dcw, dpw


def validate(holo):
    state = public_phase_selector_initial_state(holo)
    cos, sin, short, long, cw, pw = state_arrays(state)
    var_index, indices, signs = arrays_for(holo)
    params = SelfOrganizingFlowParameters()
    d = polynomial_phase_selector_flow_derivative(holo, state)
    ref = np.concatenate(
        (np.asarray(d.phase_cosine), np.asarray(d.phase_sine),
         np.asarray(d.short_memory), np.asarray(d.long_memory),
         np.asarray(d.clause_selector).reshape(-1),
         np.asarray(d.pair_selector).reshape(-1))
    )
    got = derivative_arrays(holo, cos, sin, short, long, cw, pw, indices, signs,
                            params, 20.0, 10.0, 4.0, "exact_product")
    got = np.concatenate(
        (got[0], got[1], got[2], got[3], got[4].reshape(-1), got[5].reshape(-1))
    )
    return float(np.max(np.abs(got - ref)))


def step_arrays(holo, cos, sin, short, long, cw, pw, indices, signs,
                params, h, selector_rate, boundary_release_rate,
                truth_gain, gradient_mode):
    dcos, dsin, dshort, dlong, dcw, dpw = derivative_arrays(
        holo, cos, sin, short, long, cw, pw, indices, signs,
        params, selector_rate, boundary_release_rate, truth_gain, gradient_mode,
    )
    raw_cos = cos + h * dcos
    raw_sin = sin + h * dsin
    norm = np.sqrt(raw_cos * raw_cos + raw_sin * raw_sin)
    cos = raw_cos / norm
    sin = raw_sin / norm
    short = np.clip(short + h * dshort, 0.0, 1.0)
    cap = max(1.0, params.long_memory_cap_factor * max(1, len(short)))
    long = np.clip(long + h * dlong, 0.0, cap)
    cw_raw = np.maximum(cw + h * dcw, 0.0)
    cw = cw_raw / cw_raw.sum(axis=1, keepdims=True)
    pw_raw = np.maximum(pw + h * dpw, 0.0)
    pw = pw_raw / pw_raw.sum(axis=2, keepdims=True)
    return cos, sin, short, long, cw, pw


def run_foliation(holo, pvars, qvars, params, h, selector_rate,
                  boundary_release_rate, truth_gain, gradient_mode,
                  perturbation, max_steps=10000):
    state = public_phase_selector_initial_state(holo, perturbation=perturbation)
    cos, sin, short, long, cw, pw = state_arrays(state)
    var_index, indices, signs = arrays_for(holo)
    n = len(cos)
    m = len(short)
    starts = time.perf_counter()
    for step in range(max_steps + 1):
        # vectorized clause satisfaction
        live = np.any(signs * cos[indices] > 0.0, axis=1)
        if np.all(live):
            elapsed = time.perf_counter() - starts
            p_hat = sum((1 << i) for i, name in enumerate(pvars)
                        if cos[var_index[name]] > 0.0)
            q_hat = sum((1 << i) for i, name in enumerate(qvars)
                        if cos[var_index[name]] > 0.0)
            return {
                "steps": step,
                "seconds": elapsed,
                "converged": True,
                "p_hat": int(p_hat),
                "q_hat": int(q_hat),
                "tape_bytes": int(step * (2 * n + 11 * m) * 8),
            }
        if step == max_steps:
            break
        cos, sin, short, long, cw, pw = step_arrays(
            holo, cos, sin, short, long, cw, pw, indices, signs,
            params, h, selector_rate, boundary_release_rate, truth_gain,
            gradient_mode,
        )
    elapsed = time.perf_counter() - starts
    return {
        "steps": max_steps,
        "seconds": elapsed,
        "converged": False,
        "p_hat": None,
        "q_hat": None,
        "tape_bytes": int(max_steps * (2 * n + 11 * m) * 8),
    }


def main():
    print("=" * 104)
    print("EXPERIMENT V21 — MULTI-FOLIATION SWEEP ON N=35 FACTORING SAT")
    print("=" * 104)
    N = 35
    cnf, holo, pvars, qvars = v19.factor_cnf(N)
    print(f"  N={N}, variables={len(holo.variables)}, clauses={len(holo.clauses)}")
    print(f"  vectorized derivative max error vs reference: {validate(holo):.3e}")

    rng = np.random.default_rng(20261129)
    foliations = 100
    max_steps = 10000
    results = []
    print(f"\n  {'i':>3} {'h':>7} {'sel':>5} {'rel':>5} {'gain':>5} "
          f"{'cap':>8} {'pert':>6} {'mode':>13} {'steps':>6} {'s':>7} "
          f"{'factor':>8}")
    print("  " + "-" * 86)
    for i in range(foliations):
        params = SelfOrganizingFlowParameters(
            alpha=float(rng.choice([2.5, 5.0, 10.0])),
            beta=float(rng.choice([10.0, 20.0, 40.0])),
            gamma=float(rng.choice([0.25, 0.35, 0.49])),
            delta=float(rng.choice([0.02, 0.05, 0.1])),
            zeta=float(rng.choice([0.0, 0.1, 0.2])),
            long_memory_cap_factor=float(rng.choice([1.0e2, 1.0e4, 1.0e6])),
        )
        h = float(rng.choice([5.0e-4, 1.0e-3, 2.0e-3, 5.0e-3]))
        selector_rate = float(rng.choice([10.0, 20.0, 40.0]))
        boundary_release_rate = float(rng.choice([5.0, 10.0, 20.0]))
        truth_gain = float(rng.choice([2.0, 4.0, 8.0]))
        perturbation = float(rng.choice([0.005, 0.01, 0.02]))
        mode = str(rng.choice(["exact_product", "selector_min"]))
        # clause-order permutation is a gauge; include it for half the runs
        if i % 2 == 0:
            perm = rng.permutation(len(holo.clauses))
            holo_i = ConstraintHolo.build(
                holo.variables, tuple(holo.clauses[j] for j in perm)
            )
        else:
            holo_i = holo
        r = run_foliation(
            holo_i, pvars, qvars, params, h, selector_rate,
            boundary_release_rate, truth_gain, mode, perturbation,
            max_steps=max_steps,
        )
        factor_ok = (
            r["p_hat"] is not None
            and r["q_hat"] is not None
            and r["p_hat"] * r["q_hat"] == N
            and 1 < r["p_hat"] < N
            and 1 < r["q_hat"] < N
        )
        r.update({
            "i": i, "h": h, "selector_rate": selector_rate,
            "boundary_release_rate": boundary_release_rate,
            "truth_gain": truth_gain, "perturbation": perturbation,
            "mode": mode, "params": params.__dict__,
            "factor_ok": bool(factor_ok),
        })
        results.append(r)
        print(f"  {i:>3} {h:>7.4f} {selector_rate:>5.0f} "
              f"{boundary_release_rate:>5.0f} {truth_gain:>5.0f} "
              f"{params.long_memory_cap_factor:>8.0e} {perturbation:>6.3f} "
              f"{mode:>13} {r['steps']:>6} {r['seconds']:>7.2f} "
              f"{str(factor_ok):>8}")
        with open(Path(__file__).with_name("exp_v21_multifoliation_35_results.json"), "w") as f:
            json.dump(results, f, indent=1)

    successes = [r for r in results if r["factor_ok"]]
    print("\n" + "=" * 104)
    print("V21 VERDICT")
    print("=" * 104)
    print(f"  foliations: {len(results)}")
    print(f"  successes: {len(successes)}")
    if successes:
        pairs = sorted({(min(r["p_hat"], r["q_hat"]), max(r["p_hat"], r["q_hat"]))
                        for r in successes})
        print(f"  witness pairs: {pairs}")
        print(f"  min steps: {min(r['steps'] for r in successes)}")
        print(f"  max steps: {max(r['steps'] for r in successes)}")
    print("  causal invariance: successful foliations should agree on the")
    print("  canonical factor pair. If they do, the multiway graph is causally")
    print("  invariant at this scale. If they do not, the encoding or the")
    print("  foliation family is not capturing the same problem.")


if __name__ == "__main__":
    main()
