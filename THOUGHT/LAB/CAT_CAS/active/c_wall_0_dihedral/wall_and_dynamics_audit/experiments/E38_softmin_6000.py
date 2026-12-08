"""E38: fix2 softmin at T = 6000 with independent random inits.

FRAME: calibration

CONSTRUCTION INPUTS: the bare 128-node cycle, tau = 0.05, box = 1, 15 random inits.

VERIFICATION INPUTS: the violation at T = 0, 500, ..., 6000; the acceptance test; the
late-window mean and slope. Pre-registered in goals/PREREGISTRATION_TASK3.md.

Execution is one process per seed. The design is unchanged: T = 6000, 15 seeds,
logging every 500. Only the wall-clock strategy is parallel.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E38_softmin_6000.py
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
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
sys.path.insert(0, str(HERE))
sys.path.insert(
    0,
    str(_cc_root() / "baselines/b08_phase_bm_reference/exp50_root/"
        "50_6_fixed_point_substrate/14_noncollapse_frontier"),
)

from ablation_flow import P, accepts, max_violation, step  # noqa: E402
from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    xor_edge_clauses,
)

N = 128
H = 0.002
T_MAX = 6000.0
SEEDS = 15
MARK = 500.0
GRID = np.arange(0.0, T_MAX + 1.0, MARK)


def _problem():
    edges = [(i, (i + 1) % N) for i in range(N)]
    holo = ConstraintHolo.build(
        tuple(f"x{i}" for i in range(N)),
        tuple(c for a, b in edges for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)))
    index = {x: i for i, x in enumerate(holo.variables)}
    idx = np.asarray([[index[l.variable] for l in c.literals] for c in holo.clauses],
                     dtype=np.int64)
    sgn = np.asarray([[1.0 if l.positive else -1.0 for l in c.literals]
                      for c in holo.clauses], dtype=float)
    return holo, idx, sgn


def run_one(seed):
    holo, idx, sgn = _problem()
    params = P()
    cap = int(T_MAX / H)
    every = int(MARK / H)
    rng = np.random.default_rng(910001 + 977 * seed)
    v = rng.uniform(-0.01, 0.01, N)
    sh = np.ones(len(holo.clauses))
    lo = np.ones(len(holo.clauses))
    marks = {}
    solved = False
    solved_at = None
    for k in range(cap + 1):
        if k % every == 0:
            marks[float(k * H)] = float(max_violation(idx, sgn, v))
        if max_violation(idx, sgn, v) < 0.5 and accepts(idx, sgn, v):
            solved = True
            solved_at = float(k * H)
            break
        v, sh, lo = step(idx, sgn, v, sh, lo, params, H, box=1.0, tau=0.05)
    final = float(max_violation(idx, sgn, v))
    if solved:
        for t in GRID:
            marks.setdefault(float(t), final)
    return {"seed": seed, "marks": {str(k): val for k, val in marks.items()},
            "solved": solved, "solved_at": solved_at, "final": final}


def main():
    print(f"fix2 softmin tau=0.05 box=1, T={T_MAX} ({int(T_MAX / H)} steps),"
          f" {SEEDS} random inits, {os.cpu_count()} cores")
    with ProcessPoolExecutor(max_workers=min(SEEDS, os.cpu_count() or 1)) as ex:
        rows = list(ex.map(run_one, range(SEEDS)))

    print(f"{'seed':>4} " + " ".join(f"T={int(t):>5}" for t in GRID))
    for r in rows:
        shown = " ".join(f"{r['marks'][str(t)]:7.4f}" for t in GRID)
        print(f"{r['seed']:>4} {shown}  solved={r['solved']}", flush=True)

    late = [np.mean([r["marks"][str(t)] for t in GRID if t >= 3000.0])
            for r in rows]
    finals = [r["final"] for r in rows]
    slopes = []
    for r in rows:
        ts = np.asarray([t for t in GRID if t >= 3000.0])
        vs = np.asarray([r["marks"][str(t)] for t in ts])
        slopes.append(float(np.polyfit(ts, vs, 1)[0]))
    late_mean = float(np.mean(late))
    slope_mean = float(np.mean(slopes))
    solved = sum(1 for r in rows if r["solved"])

    if solved > 0 or late_mean < 0.5:
        horn = "WITNESS"
    elif abs(late_mean - 0.5) < 0.05:
        horn = "RE-SYMMETRIZATION"
    else:
        horn = "FLOOR"

    print(f"\nsolved {solved}/{SEEDS}")
    print(f"final violation: mean {np.mean(finals):.4f} sd {np.std(finals):.4f}"
          f" min {np.min(finals):.4f} max {np.max(finals):.4f}")
    print(f"late window [3000,6000]: mean {late_mean:.4f}"
          f"  slope {slope_mean:+.2e} per unit")
    print(f"HORN {horn}")

    checks = [
        ("every seed has a full set of marks",
         all(len(r["marks"]) == len(GRID) for r in rows)),
        ("the late window exists for every seed", len(late) == SEEDS),
        ("the asymptote is classified", horn in
         ("WITNESS", "RE-SYMMETRIZATION", "FLOOR")),
    ]
    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"FAIL  {len(failed)} check(s) failed")
        for name in failed:
            print(f"  - {name}")
    else:
        print(f"PASS  {len(checks)} checks   HORN {horn}")
    print("=" * 78)

    (HERE / "E38_softmin_6000.json").write_text(json.dumps(
        {"T": T_MAX, "seeds": SEEDS, "rows": rows, "solved": solved,
         "late_mean": late_mean, "slope_mean": slope_mean, "horn": horn,
         "checks": [{"name": x, "pass": bool(ok)} for x, ok in checks],
         "pass": not failed}, indent=2))
    print("wrote E38_softmin_6000.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
