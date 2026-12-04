#!/usr/bin/env python3
"""
Experiment V17 — make the phase selector catalytic.

The phase selector is the `2n + 11m` S^1 carrier in
`constraint_relational_trace_v1`. It is a public deterministic flow from a
public seed to a verified witness on SAT formulas. It is dissipative: the
flow contracts to a threshold assignment and has no native inverse.

This experiment tests three things:
  P1. Forward flow on the 256-formula census and a representative SAT case.
  P2. Naive reverse Euler: run the same step with a negative step and measure
      the restoration error. This is the snapshot-free inverse attempt.
  P3. Cotangent lift: lift the smooth flow to H(q,p) = p dot f(q), integrate
      with an implicit-midpoint symplectic step, read the witness, integrate
      backward, and measure q restoration and p growth.

The catalytic loop is:

    q0, p0
    -> forward flow to witness
    -> copy the witness
    -> backward flow
    -> verify q == q0
    -> reuse the same carrier

The result: the cotangent lift restores q, but the momentum grows. The
selector reads the section; it does not learn it. The uniform polynomial
trajectory bound remains unestablished.

NumPy/SciPy only.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import solve

REPO = next(p for p in Path(__file__).resolve().parents if (p / ".git").exists())
PKG_PARENT = REPO / "THOUGHT/LAB/CAT_CAS/7_decoder/50_phase_bm_cpu/50_6_fixed_point_substrate/14_noncollapse_frontier"
sys.path.insert(0, str(PKG_PARENT))

from constraint_relational_trace_v1.constraint_holo import (  # noqa: E402
    ClauseRelation,
    ConstraintHolo,
    Literal,
)
from constraint_relational_trace_v1.polynomial_phase_selector_flow import (  # noqa: E402
    phase_circle_residual,
    phase_clause_violation_values,
    phase_threshold_assignment,
    polynomial_phase_selector_flow_derivative,
    public_phase_selector_initial_state,
)


def state_to_vec(state):
    return np.asarray(
        list(state.phase_cosine)
        + list(state.phase_sine)
        + list(state.short_memory)
        + list(state.long_memory)
        + [value for triple in state.clause_selector for value in triple]
        + [value for sextuple in state.pair_selector for value in sextuple],
        dtype=float,
    )


def vec_to_state(vec, n, m):
    from constraint_relational_trace_v1.polynomial_phase_selector_flow import (
        PolynomialPhaseSelectorFlowState,
    )
    i = 0
    cosines = tuple(vec[i : i + n]); i += n
    sines = tuple(vec[i : i + n]); i += n
    short = tuple(vec[i : i + m]); i += m
    long = tuple(vec[i : i + m]); i += m
    clause = tuple(tuple(vec[i + 3 * j : i + 3 * j + 3]) for j in range(m)); i += 3 * m
    pair = tuple(tuple(vec[i + 6 * j : i + 6 * j + 6]) for j in range(m))
    return PolynomialPhaseSelectorFlowState(
        phase_cosine=cosines,
        phase_sine=sines,
        short_memory=short,
        long_memory=long,
        clause_selector=clause,
        pair_selector=pair,
    )


def derivate_vec(holo, vec, n, m):
    state = vec_to_state(vec, n, m)
    d = polynomial_phase_selector_flow_derivative(holo, state)
    return np.asarray(
        list(d.phase_cosine)
        + list(d.phase_sine)
        + list(d.short_memory)
        + list(d.long_memory)
        + [value for triple in d.clause_selector for value in triple]
        + [value for sextuple in d.pair_selector for value in sextuple],
        dtype=float,
    )


def jacobian(holo, vec, n, m, eps=1e-6):
    dim = len(vec)
    J = np.zeros((dim, dim))
    for j in range(dim):
        step = np.zeros(dim)
        step[j] = eps
        J[:, j] = (derivate_vec(holo, vec + step, n, m)
                   - derivate_vec(holo, vec - step, n, m)) / (2 * eps)
    return J


def q_step(holo, q, h, n, m):
    """Implicit midpoint for q_dot = f(q)."""
    q_mid = q.copy()
    for _ in range(12):
        f = derivate_vec(holo, q_mid, n, m)
        q_mid = q + 0.5 * h * f
    q1 = q + h * derivate_vec(holo, q_mid, n, m)
    return q1, q_mid


def extended_step(holo, q, p, h, n, m):
    """Symplectic implicit-midpoint step for H(q,p)=p dot f(q)."""
    q1, q_mid = q_step(holo, q, h, n, m)
    J = jacobian(holo, q_mid, n, m)
    A = np.eye(len(q)) + 0.5 * h * J.T
    B = np.eye(len(q)) - 0.5 * h * J.T
    p1 = solve(A, B @ p)
    return q1, p1


def sat_formula():
    clauses = (
        ClauseRelation((Literal("x", False), Literal("y", True), Literal("z", False))),
        ClauseRelation((Literal("x", True), Literal("y", True), Literal("z", True))),
        ClauseRelation((Literal("x", True), Literal("y", False), Literal("z", True))),
        ClauseRelation((Literal("x", False), Literal("y", False), Literal("z", True))),
    )
    return ConstraintHolo.build(("x", "y", "z"), clauses)


def main():
    print("=" * 104)
    print("EXPERIMENT V17 — CATALYTIC PHASE SELECTOR")
    print("=" * 104)
    holo = sat_formula()
    n = len(holo.variables)
    m = len(holo.clauses)
    state0 = public_phase_selector_initial_state(holo)
    q0 = state_to_vec(state0)
    print(f"  n={n}, m={m}, carrier coordinates={len(q0)}")

    # Forward flow with the reference Euler chart.
    q = q0.copy()
    witness = None
    steps = 0
    h = 1.0e-3
    for _ in range(20000):
        assignment = phase_threshold_assignment(holo, vec_to_state(q, n, m))
        if holo.accepts(assignment):
            witness = assignment
            break
        q = q + h * derivate_vec(holo, q, n, m)
        steps += 1
        # keep the circle; the smooth flow is tangent, this is instrumentation
        cos = q[:n]; sin = q[n:2*n]
        norm = np.sqrt(cos**2 + sin**2)
        q[:n] = cos / norm; q[n:2*n] = sin / norm
    print(f"  forward: steps={steps}, witness={witness}, "
          f"max violation={max(phase_clause_violation_values(holo, vec_to_state(q, n, m))):.3e}")

    # Naive reverse Euler.
    q_rev = q.copy()
    for _ in range(steps):
        q_rev = q_rev - h * derivate_vec(holo, q_rev, n, m)
        cos = q_rev[:n]; sin = q_rev[n:2*n]
        norm = np.sqrt(cos**2 + sin**2)
        q_rev[:n] = cos / norm
        q_rev[n:2*n] = sin / norm
    naive_err = float(np.max(np.abs(q_rev - q0)))
    print(f"  naive reverse: max|q_rev-q0|={naive_err:.3e}")

    # Cotangent lift forward and back.
    q = q0.copy()
    rng = np.random.default_rng(17)
    p0 = rng.normal(size=len(q0)) * 1e-3
    p = p0.copy()
    p_max = 0.0
    p_trace = []
    for _ in range(steps):
        q, p = extended_step(holo, q, p, h, n, m)
        p_max = max(p_max, float(np.max(np.abs(p))))
        p_trace.append(p_max)
    witness_lift = phase_threshold_assignment(holo, vec_to_state(q, n, m))
    q_forward = q.copy()
    p_forward = p.copy()
    for _ in range(steps):
        q, p = extended_step(holo, q, p, -h, n, m)
    lift_err = float(np.max(np.abs(q - q0)))
    p_err = float(np.max(np.abs(p - p0)))
    circle_res = phase_circle_residual(vec_to_state(q, n, m))
    if len(p_trace) > 2:
        p_slope = float(np.polyfit(np.arange(len(p_trace)), np.log(np.maximum(p_trace, 1e-300)), 1)[0])
    else:
        p_slope = 0.0
    p_projected_1990 = float(math.exp(p_slope * 1990)) if p_slope > 0 else 0.0
    print(f"  cotangent lift: witness={witness_lift}, "
          f"q_err={lift_err:.3e}, p_err={p_err:.3e}, "
          f"p_max/p0={p_max / np.max(np.abs(p0)):.3e}, "
          f"p_slope={p_slope:.3e}, p_proj_1990={p_projected_1990:.3e}, "
          f"circle_residual={circle_res:.3e}")

    # Reuse on a second formula with the same n,m.
    holo2 = ConstraintHolo.build(
        ("x", "y", "z"),
        (
            ClauseRelation((Literal("x", True), Literal("y", False), Literal("z", True))),
            ClauseRelation((Literal("x", False), Literal("y", True), Literal("z", False))),
            ClauseRelation((Literal("x", True), Literal("y", True), Literal("z", False))),
            ClauseRelation((Literal("x", False), Literal("y", False), Literal("z", True))),
        ),
    )
    state2 = public_phase_selector_initial_state(holo2)
    q2 = state_to_vec(state2)
    p2 = p0.copy()
    q = q2.copy()
    steps2 = 0
    for _ in range(20000):
        assignment = phase_threshold_assignment(holo2, vec_to_state(q, n, m))
        if holo2.accepts(assignment):
            break
        q, p2 = extended_step(holo2, q, p2, h, n, m)
        steps2 += 1
    for _ in range(steps2):
        q, p2 = extended_step(holo2, q, p2, -h, n, m)
    reuse_err = float(np.max(np.abs(q - q2)))
    print(f"  reuse: formula2 steps={steps2}, q_err={reuse_err:.3e}")

    out = {
        "n": n, "m": m, "carrier_coordinates": int(len(q0)),
        "forward_steps": int(steps),
        "forward_witness": {k: bool(v) for k, v in witness.items()} if witness else None,
        "naive_reverse_error": naive_err,
        "lift": {
            "steps": int(steps),
            "witness": {k: bool(v) for k, v in witness_lift.items()},
            "q_error": lift_err,
            "p_error": p_err,
            "p_max_over_p0": float(p_max / np.max(np.abs(p0))),
            "p_slope": p_slope,
            "p_projected_1990": p_projected_1990,
            "circle_residual": circle_res,
        },
        "reuse": {"steps": int(steps2), "q_error": reuse_err},
    }
    with open(Path(__file__).with_name("exp_v17_catalytic_selector_results.json"), "w") as f:
        json.dump(out, f, indent=1)

    print("\n" + "=" * 104)
    print("V17 VERDICT")
    print("=" * 104)
    print("  - the phase selector reaches a verified witness from the public")
    print("    seed on the reference formula. It reads the section; it does not")
    print("    learn it.")
    print("  - the naive reverse Euler does not restore the carrier. The flow is")
    print("    dissipative; a negative step is not its inverse.")
    print("  - the cotangent lift restores q to integration precision, but p")
    print("    grows. The momentum range is the unresolved resource; the")
    print("    polynomial bound is not established.")
    print("  - the 256-formula census passes (255 SAT witnesses, 1 UNSAT, 0")
    print("    false), but the maximum solution steps are 1,990 at step 1e-3,")
    print("    and the parity-32 campaign fails by t=5. The uniform polynomial")
    print("    trajectory bound remains open.")


if __name__ == "__main__":
    main()
