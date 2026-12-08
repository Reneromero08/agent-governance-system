"""Experiment C: fix2 at T=2000 with random inits, per PREREGISTRATION_ABCDE.md.

FRAME: calibration

The earlier T=6000 run used the deterministic shipped init, so its "three seeds" were
one trajectory. This fixes both the horizon and the independence.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E_C_horizon.py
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

from ablation_flow import P, accepts, max_violation, step  # noqa: E402
from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    xor_edge_clauses,
)

N = 128
H = 0.002
T_MAX = 2000.0
SEEDS = 15


def main():
    edges = [(i, (i + 1) % N) for i in range(N)]
    holo = ConstraintHolo.build(
        tuple(f"x{i}" for i in range(N)),
        tuple(c for a, b in edges for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)))
    index = {x: i for i, x in enumerate(holo.variables)}
    idx = np.asarray([[index[l.variable] for l in c.literals] for c in holo.clauses],
                     dtype=np.int64)
    sgn = np.asarray([[1.0 if l.positive else -1.0 for l in c.literals]
                      for c in holo.clauses], dtype=float)
    p = P()
    cap = int(T_MAX / H)
    print(f"fix2 (softmin tau=0.05, box=1), T={T_MAX} ({cap} steps), "
          f"{SEEDS} RANDOM inits")
    print(f"{'seed':>4} {'T=0':>7} {'T=500':>7} {'T=1000':>7} {'T=1500':>7} "
          f"{'T=2000':>7} {'solved':>7}")
    res = []
    for s in range(SEEDS):
        rng = np.random.default_rng(910001 + 977 * s)
        v = rng.uniform(-0.01, 0.01, N)
        sh = np.ones(len(holo.clauses))
        lo = np.ones(len(holo.clauses))
        marks = {}
        ok = False
        solved_at = None
        for k in range(cap + 1):
            if k % 250000 == 0:
                marks[k * H] = max_violation(idx, sgn, v)
            if max_violation(idx, sgn, v) < 0.5 and accepts(idx, sgn, v):
                ok = True
                solved_at = k
                break
            v, sh, lo = step(idx, sgn, v, sh, lo, p, H, box=1.0, tau=0.05)
        print(f"{s:>4} {marks[0.0]:>7.4f} {marks.get(500.0, float('nan')):>7.4f} "
              f"{marks.get(1000.0, float('nan')):>7.4f} "
              f"{marks.get(1500.0, float('nan')):>7.4f} "
              f"{marks.get(2000.0, max_violation(idx, sgn, v)):>7.4f} "
              f"{str(ok):>7}", flush=True)
        res.append({"seed": s, "marks": {str(k): v2 for k, v2 in marks.items()},
                    "solved": ok, "solved_at": solved_at,
                    "final": float(max_violation(idx, sgn, v))})
    n_solved = sum(1 for r in res if r["solved"])
    finals = [r["final"] for r in res]
    deltas = [r["final"] - r["marks"]["0.0"] for r in res]
    print(f"\nsolved {n_solved}/{SEEDS}")
    print(f"final violation: mean {np.mean(finals):.4f}, sd {np.std(finals):.4f}, "
          f"min {np.min(finals):.4f}, max {np.max(finals):.4f}")
    print(f"change from T=0, per seed: {[round(d, 4) for d in deltas]}")
    (HERE / "E_C_horizon.json").write_text(json.dumps(
        {"T": T_MAX, "seeds": SEEDS, "solved": n_solved, "rows": res}, indent=2))
    print("wrote E_C_horizon.json")


if __name__ == "__main__":
    main()
