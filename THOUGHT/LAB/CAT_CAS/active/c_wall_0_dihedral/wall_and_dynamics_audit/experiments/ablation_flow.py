"""Ablation of the clause flow: three features varied one at a time.

FRAME: calibration

Design (Qwen, 2026-11-30). State space and update rule are held fixed; only one
feature changes per cell.

  fix 1  box width        [-1,1] hard clamp  ->  [-4,4]
         tests whether the boundary the flow saturates is what freezes it
  fix 2  smooth the min   hard min / hard argmin mask  ->  log-sum-exp / softmax
         tests whether the non-smooth kink is what the chatter runs along
  fix 3  init off threshold   shipped 0.01*(i+1)/n  ->  10x that
         tests whether starting within 1% of the acceptance threshold matters

tau = None reproduces the original exactly. validate() asserts that to 0.0
against vector_flow.step before any ablation is run.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/ablation_flow.py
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


class P:
    def __init__(self, alpha=5.0, beta=20.0, gamma=0.25, delta=0.05,
                 epsilon=1.0e-3, zeta=0.1, cap_factor=1.0e4):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.epsilon = epsilon
        self.zeta = zeta
        self.cap_factor = cap_factor


def _lse_min(d, tau):
    """Soft minimum along the last axis, stable. tau=None -> exact min."""
    if tau is None:
        return d.min(axis=-1)
    a = -d / tau
    mx = a.max(axis=-1, keepdims=True)
    return -tau * (mx.squeeze(-1) + np.log(np.exp(a - mx).sum(axis=-1)))


def _soft_mask(d, tau):
    """Weights summing to 1 that approach the argmin indicator as tau -> 0."""
    if tau is None:
        m = d.min(axis=-1, keepdims=True)
        return (np.abs(d - m) <= BETWEEN).astype(float)
    a = -d / tau
    mx = a.max(axis=-1, keepdims=True)
    e = np.exp(a - mx)
    return e / e.sum(axis=-1, keepdims=True)


def _others(d):
    """For 3 literals, the pair of the other two, shape (m,3,2)."""
    return np.stack([d[:, [1, 2]], d[:, [0, 2]], d[:, [0, 1]]], axis=1)


def step(idx, sgn, v, short, long, p, h, box=1.0, tau=None):
    defects = 1.0 - sgn * v[idx]                      # (m,3)
    minimum = _lse_min(defects, tau)                  # (m,)
    constraints = 0.5 * minimum

    om = _lse_min(_others(defects), tau)              # (m,3)
    grad = 0.5 * sgn * om
    w = _soft_mask(defects, tau)
    rigid = w * (0.5 * (sgn - v[idx]))

    contrib = (long[:, None] * short[:, None] * grad
               + (1.0 + p.zeta * long[:, None]) * (1.0 - short[:, None]) * rigid)

    nvars = v.shape[0]
    dv = np.bincount(idx.ravel(), weights=contrib.ravel(), minlength=nvars)

    ds = p.beta * (short + p.epsilon) * (constraints - p.gamma)
    dl = p.alpha * (constraints - p.delta)
    cap = max(1.0, p.cap_factor * max(1, len(short)))

    dv = np.where((v <= -box) & (dv < 0), 0.0, dv)
    dv = np.where((v >= box) & (dv > 0), 0.0, dv)
    ds = np.where((short <= 0.0) & (ds < 0), 0.0, ds)
    ds = np.where((short >= 1.0) & (ds > 0), 0.0, ds)
    dl = np.where((long <= 1.0) & (dl < 0), 0.0, dl)
    dl = np.where((long >= cap) & (dl > 0), 0.0, dl)

    v = np.clip(v + h * dv, -box, box)
    short = np.clip(short + h * ds, 0.0, 1.0)
    long = np.clip(long + h * dl, 1.0, cap)
    return v, short, long


def max_violation(idx, sgn, v):
    d = 1.0 - sgn * v[idx]
    return float((0.5 * d.min(axis=1)).max())


def accepts(idx, sgn, v):
    return bool(np.any(sgn * v[idx] > 0.0, axis=1).all())


def validate(n=32, steps=200):
    import sys
    from pathlib import Path
    here = Path(__file__).resolve().parent
    repo = _repo_root()
    sys.path.insert(0, str(here))
    sys.path.insert(
        0,
        str(repo) + "/"
        "THOUGHT/LAB/CAT_CAS/baselines/b08_phase_bm_reference/phase6_construct_terminus"
        "/14_noncollapse_frontier")
    import vector_flow as vf
    from constraint_relational_trace_v1.constraint_holo import ConstraintHolo
    from constraint_relational_trace_v1.structured_clause_families import xor_edge_clauses

    edges = [(i, (i + 1) % n) for i in range(n)]
    holo = ConstraintHolo.build(
        tuple(f"x{i}" for i in range(n)),
        tuple(c for a, b in edges for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)))
    idx, sgn = vf.arrays(holo)
    rng = np.random.default_rng(0)
    v0 = rng.uniform(-0.01, 0.01, n)
    a = (v0.copy(), np.ones(len(holo.clauses)), np.ones(len(holo.clauses)))
    b = (v0.copy(), np.ones(len(holo.clauses)), np.ones(len(holo.clauses)))
    pv, p = vf.VecParams(), P()
    worst = 0.0
    for _ in range(steps):
        a = vf.step(idx, sgn, *a, pv, 0.002)
        b = step(idx, sgn, *b, p, 0.002, box=1.0, tau=None)
        worst = max(worst,
                    abs(a[0] - b[0]).max(), abs(a[1] - b[1]).max(),
                    abs(a[2] - b[2]).max())
    print(f"  validate: max deviation from vector_flow.step = {worst:.3e}")
    assert worst < 1e-12, "ablation step does not reproduce the original"
    print("  VALIDATED")


if __name__ == "__main__":
    validate()
