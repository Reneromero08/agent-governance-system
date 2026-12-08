"""E1: the bare cycle, alone. Pre-registered in PREREGISTRATION_2026_11_30.md.

FRAME: calibration

n=128 cycle, no tree, no hub, every node degree 2, 128 edges, rank 127, exactly 2
solutions related by the global flip.

Free parameter: initial voltage scale s in {0.01, 0.1, 0.5}. Everything else fixed.
  20 seeds at T=600           -> p and a coarse trajectory
   5 seeds at T=2000          -> full trajectory, descriptive only
Deliverable is the trajectory: max-violation, voltage variance, time-to-witness.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E1_bare_cycle.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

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


HERE = Path(__file__).resolve().parent
REPO = _repo_root()
sys.path.insert(0, str(HERE))
sys.path.insert(
    0,
    str(REPO) + "/"
    "THOUGHT/LAB/CAT_CAS/baselines/b08_phase_bm_reference/phase6_construct_terminus/"
    "14_noncollapse_frontier",
)

from vector_flow import VecParams, arrays, accepts, max_violation, step  # noqa: E402
from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    xor_edge_clauses,
)

N = 128
H = 0.002


def bare_cycle(n):
    edges = [(i, (i + 1) % n) for i in range(n)]
    holo = ConstraintHolo.build(
        tuple(f"x{i}" for i in range(n)),
        tuple(c for a, b in edges for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)),
    )
    return holo, edges


def run(holo, s, init_seed, t_max, sample_every):
    idx, sgn = arrays(holo)
    rng = np.random.default_rng(init_seed)
    v = rng.uniform(-s, s, len(holo.variables))
    sh = np.ones(len(holo.clauses))
    lo = np.ones(len(holo.clauses))
    p = VecParams()
    cap = int(t_max / H)
    traj = []
    solved_at = None
    final_v = float("nan")
    final_var = float("nan")
    for k in range(cap + 1):
        mv = max_violation(idx, sgn, v)
        final_v, final_var = mv, float(np.var(v))
        if k % sample_every == 0:
            traj.append((k, round(mv, 5), round(final_var, 8)))
        if solved_at is None and mv < 0.5 and accepts(idx, sgn, v):
            solved_at = k
            break
        v, sh, lo = step(idx, sgn, v, sh, lo, p, H)
    return solved_at, final_v, final_var, traj


def gf2_rank(n, edges):
    basis = {}
    for a, b in edges:
        mask = (1 << a) | (1 << b)
        while mask:
            top = mask.bit_length() - 1
            if top in basis:
                mask ^= basis[top]
            else:
                basis[top] = mask
                break
    return len(basis)


def wilson(k, m, z=1.959963985):
    if m == 0:
        return 0.0, 1.0
    pp = k / m
    d = 1 + z * z / m
    c = (pp + z * z / (2 * m)) / d
    hw = z * math_sqrt(pp * (1 - pp) / m + z * z / (4 * m * m)) / d
    return max(0.0, c - hw), min(1.0, c + hw)


from math import sqrt as math_sqrt  # noqa: E402

out = {"n": N, "h": H, "shape": "bare cycle, degree 2, 2 solutions"}
holo, edges = bare_cycle(N)
r = gf2_rank(N, edges)
print(f"bare cycle n={N}: {len(edges)} edges, rank {r}, "
      f"{2 ** (N - r)} solutions, 2-core {N}", flush=True)

SCALES = (0.01, 0.1, 0.5)
print("\n--- 20 seeds at T=600 ---")
print(f"{'s':>6} {'solved':>8} {'p':>6} {'95% CI':>14} {'final maxviol (mean)':>22}",
      flush=True)
rows = []
for s in SCALES:
    oks, finals = [], []
    for t in range(20):
        solved, fv, fvar, _traj = run(holo, s, 120001 + 977 * t, 600.0, 10 ** 9)
        oks.append(solved is not None)
        finals.append(fv)
    k = sum(oks)
    lo, hi = wilson(k, len(oks))
    print(f"{s:>6} {k:>3}/{len(oks):<3} {k/len(oks):>6.2f} [{lo:.2f},{hi:.2f}] "
          f"{np.mean(finals):>22.5f}", flush=True)
    rows.append({"s": s, "solved": k, "n": len(oks), "ci95": [lo, hi]})
out["T600"] = rows

print("\n--- 5 seeds at T=2000, full trajectory ---")
long_rows = []
for s in SCALES:
    print(f"  s={s}", flush=True)
    for t in range(5):
        solved, fv, fvar, traj = run(holo, s, 220001 + 977 * t, 2000.0, 25000)
        vt = [x[2] for x in traj]
        mv = [x[1] for x in traj]
        print(f"    seed {t}: solved={solved}  maxviol {mv[0]:.4f}->{mv[-1]:.4f}"
              f"  var {vt[0]:.2e}->{vt[-1]:.2e}  samples={len(traj)}", flush=True)
        long_rows.append({"s": s, "seed": t, "solved_at": solved,
                          "maxviol_start": mv[0], "maxviol_end": mv[-1],
                          "var_start": vt[0], "var_end": vt[-1],
                          "first20": mv[:12]})
out["T2000"] = long_rows

(HERE / "E1_bare_cycle_results.json").write_text(json.dumps(out, indent=2))
print(f"\nwrote {HERE / 'E1_bare_cycle_results.json'}")
