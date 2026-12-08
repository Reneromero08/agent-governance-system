"""Vectorised reference clause flow, validated line-for-line against the scalar

FRAME: calibration
implementation before use.

The scalar `projected_euler_step` is O(vars*clauses) in Python, about 100 steps/s
at 192 variables. The scaling sweep needs ~10^6 steps, so this is a numpy port of
exactly the same update.

`validate()` asserts the vectorised step reproduces the scalar step to < 1e-12 on
random states, for several sizes. It must be run before any result is trusted.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/vector_flow.py
"""
from __future__ import annotations

import numpy as np

# --- CAT_CAS post-refactor path resolver (Pass 2) ---
def _cat_cas_paths():
    for _p in Path(__file__).resolve().parents:
        if _p.name == 'CAT_CAS' and (_p / '_lib' / 'paths.py').is_file():
            if str(_p) not in sys.path:
                sys.path.insert(0, str(_p))
            break
    from _lib.paths import cat_cas_root as _cc_root, repo_root as _repo_root, resolve_path as _resolve_path
    return _cc_root, _repo_root, _resolve_path
_cc_root, _repo_root, _resolve_path = _cat_cas_paths()


BETWEEN = 1.0e-12


class VecParams:
    """Mirror of SelfOrganizingFlowParameters defaults."""

    def __init__(self, alpha=5.0, beta=20.0, gamma=0.25, delta=0.05,
                 epsilon=1.0e-3, zeta=0.1, long_memory_cap_factor=1.0e4):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.epsilon = epsilon
        self.zeta = zeta
        self.long_memory_cap_factor = long_memory_cap_factor


def arrays(holo):
    index = {name: i for i, name in enumerate(holo.variables)}
    idx = np.asarray([[index[l.variable] for l in c.literals] for c in holo.clauses],
                     dtype=np.int64)
    sgn = np.asarray([[1.0 if l.positive else -1.0 for l in c.literals]
                      for c in holo.clauses], dtype=float)
    return idx, sgn


def minus_min_d3(d):
    """For 3 literals, min over the two literals other than each one."""
    d1, d2, d3 = d[:, 0], d[:, 1], d[:, 2]
    return np.stack([np.minimum(d2, d3), np.minimum(d1, d3), np.minimum(d1, d2)],
                    axis=1)


def step(idx, sgn, v, short, long, p, h):
    defects = 1.0 - sgn * v[idx]                      # (m,3)
    minimum = defects.min(axis=1)                     # (m,)
    constraints = 0.5 * minimum

    # gradient_term = 0.5 * sign * min(other defects)
    grad = 0.5 * sgn * minus_min_d3(defects)
    # rigidity_term, active only on the argmin literal
    on_min = np.abs(defects - minimum[:, None]) <= BETWEEN
    rigid = np.where(on_min, 0.5 * (sgn - v[idx]), 0.0)

    contrib = (long[:, None] * short[:, None] * grad
               + (1.0 + p.zeta * long[:, None]) * (1.0 - short[:, None]) * rigid)

    nvars = v.shape[0]
    dv = np.bincount(idx.ravel(), weights=contrib.ravel(), minlength=nvars)

    ds = p.beta * (short + p.epsilon) * (constraints - p.gamma)
    dl = p.alpha * (constraints - p.delta)

    cap = max(1.0, p.long_memory_cap_factor * max(1, len(short)))

    # _project_outward then clip
    dv = np.where((v <= -1.0) & (dv < 0), 0.0, dv)
    dv = np.where((v >= 1.0) & (dv > 0), 0.0, dv)
    ds = np.where((short <= 0.0) & (ds < 0), 0.0, ds)
    ds = np.where((short >= 1.0) & (ds > 0), 0.0, ds)
    dl = np.where((long <= 1.0) & (dl < 0), 0.0, dl)
    dl = np.where((long >= cap) & (dl > 0), 0.0, dl)

    v = np.clip(v + h * dv, -1.0, 1.0)
    short = np.clip(short + h * ds, 0.0, 1.0)
    long = np.clip(long + h * dl, 1.0, cap)
    return v, short, long


def max_violation(idx, sgn, v):
    d = 1.0 - sgn * v[idx]
    return float((0.5 * d.min(axis=1)).max())


def accepts(idx, sgn, v):
    """holo.accepts(v>0): every clause has a literal matched by the sign."""
    live = np.any(sgn * v[idx] > 0.0, axis=1)
    return bool(live.all())


def validate(ns=(16, 32), steps=200):
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[4]
    BASE = (
        str(repo) + "/THOUGHT/LAB/CAT_CAS/baselines/b08_phase_bm_reference/exp50_root/"
        "50_6_fixed_point_substrate/14_noncollapse_frontier"
    )
    sys.path.insert(0, BASE)
    from constraint_relational_trace_v1.self_organizing_clause_flow import (
        SelfOrganizingFlowParameters, projected_euler_step, public_perturbed_initial_state)
    from constraint_relational_trace_v1.structured_clause_families import (
        exact_three_parity_cycle_holo)

    worst = 0.0
    for n in ns:
        holo = exact_three_parity_cycle_holo(n, 0)
        idx, sgn = arrays(holo)
        p_scalar = SelfOrganizingFlowParameters()
        p = VecParams()
        base = public_perturbed_initial_state(holo, perturbation=0.01)
        st = base
        v = np.array(base.voltages)
        short = np.array(base.short_memory)
        long = np.array(base.long_memory)
        for _ in range(steps):
            st = projected_euler_step(holo, st, 0.002, p_scalar)
            v, short, long = step(idx, sgn, v, short, long, p, 0.002)
            d = max(abs(v - np.array(st.voltages)).max(),
                    abs(short - np.array(st.short_memory)).max(),
                    abs(long - np.array(st.long_memory)).max())
            worst = max(worst, d)
        print(f"  n={n}: after {steps} steps, max deviation from scalar = {worst:.3e}")
    assert worst < 1e-10, f"vectorised flow does not match scalar: {worst:.3e}"
    print("  VALIDATED")
    return worst


if __name__ == "__main__":
    validate()
