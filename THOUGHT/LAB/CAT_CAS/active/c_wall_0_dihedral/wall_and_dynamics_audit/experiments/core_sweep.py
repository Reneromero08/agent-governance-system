"""The controlled 2-core experiment.

FRAME: calibration

Every prior comparison confounded three things at once: variable count, clause
density, and solution count. This holds two of them fixed and varies only the
2-core fraction.

Construction: n variables, all clauses are XOR(x, y) = 0.
  - a cycle on c variables            -> contributes a 2-core of size c
  - every remaining variable attached by one edge to an earlier variable
                                      -> a forest, peels completely

Total edges = c + (n - c) = n, so the GF(2) rank is n - 1 and EVERY instance in
the sweep has exactly 2 solutions (all-zeros and all-ones). The 2-core is exactly
the cycle, of size c.

So: n fixed, clause count fixed, solution count fixed at 2. Only c/n varies.
If p_success falls monotonically in c/n, the 2-core is the mechanism.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/core_sweep.py
"""
from __future__ import annotations

import json
import math
import random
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
SEEDS = 20
T_MAX = 200.0
HS = (0.002, 0.008)
FRACS = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)


def build(n, c, seed):
    """XOR edges: one cycle of size c, everything else a forest. Exactly 2 solutions."""
    rng = random.Random(seed)
    names = tuple(f"x{i}" for i in range(n))
    order = list(range(n))
    rng.shuffle(order)

    edges = []
    if c >= 3:
        cyc = order[:c]
        rng.shuffle(cyc)
        for i in range(c):
            edges.append((cyc[i], cyc[(i + 1) % c]))
        start = c
    else:
        start = 1

    for j in range(start, n):
        parent = rng.randrange(j)          # attach to an earlier node: acyclic
        edges.append((order[j], order[parent]))

    clauses = []
    for a, b in edges:
        clauses.extend(xor_edge_clauses(names[a], names[b], 0))
    holo = ConstraintHolo.build(names, tuple(clauses))
    return holo, edges


def core_from_edges(n, edges):
    """2-core: peel variables of degree <= 1 until none remain."""
    deg = [0] * n
    inc = [[] for _ in range(n)]
    for i, (a, b) in enumerate(edges):
        deg[a] += 1
        deg[b] += 1
        inc[a].append(i)
        inc[b].append(i)
    alive = [True] * n
    dead = [False] * len(edges)
    stack = [v for v in range(n) if deg[v] <= 1]
    while stack:
        v = stack.pop()
        if not alive[v] or deg[v] > 1:
            continue
        alive[v] = False
        for ci in inc[v]:
            if dead[ci]:
                continue
            dead[ci] = True
            for u in edges[ci]:
                if u != v and alive[u]:
                    deg[u] -= 1
                    if deg[u] <= 1:
                        stack.append(u)
    return sum(alive)


def one(holo, h, init_seed):
    idx, sgn = arrays(holo)
    rng = np.random.default_rng(init_seed)
    v = rng.uniform(-0.01, 0.01, len(holo.variables))
    short = np.ones(len(holo.clauses))
    long = np.ones(len(holo.clauses))
    p = VecParams()
    cap = int(T_MAX / h)
    for k in range(cap + 1):
        if max_violation(idx, sgn, v) < 0.5 and accepts(idx, sgn, v):
            return k, True
        v, short, long = step(idx, sgn, v, short, long, p, h)
    return cap, False


def wilson(k, m, z=1.959963985):
    if m == 0:
        return (0.0, 1.0)
    pp = k / m
    d = 1 + z * z / m
    c = (pp + z * z / (2 * m)) / d
    hw = z * math.sqrt(pp * (1 - pp) / m + z * z / (4 * m * m)) / d
    return (max(0.0, c - hw), min(1.0, c + hw))


def main():
    out = {"n": N, "seeds": SEEDS, "t_max": T_MAX, "rows": []}
    print(f"n={N} fixed, clause count = n fixed, solution count = 2 fixed")
    print(f"T_MAX={T_MAX}, {SEEDS} seeds, random init |v|<=0.01")
    print(f"{'c/n':>6} {'c':>4} {'core':>5} {'h':>7} {'solved':>8} {'p':>6} "
          f"{'95% CI':>14} {'med(T)':>8} {'p90(T)':>8}")
    for frac in FRACS:
        c = int(round(frac * N))
        for h in HS:
            steps, oks, cores = [], [], []
            for s in range(SEEDS):
                holo, edges = build(N, c, seed=31337 + 977 * s + c)
                steps.append(one(holo, h, init_seed=65537 * s + c + 11)[0])
                oks.append(steps[-1] < int(T_MAX / h))
                if s == 0:
                    # 2-core computed on the ACTUAL edges, never a reconstruction
                    cores.append(core_from_edges(N, edges))
            k = sum(oks)
            lo, hi = wilson(k, len(oks))
            arr = np.array(steps, dtype=float) * h
            print(f"{frac:>6.3f} {c:>4} {cores[0]:>5} {h:>7.3f} {k:>3}/{len(oks):<3} "
                  f"{k/len(oks):>6.2f} [{lo:.2f},{hi:.2f}] "
                  f"{np.median(arr):>8.1f} {np.percentile(arr,90):>8.1f}", flush=True)
            out["rows"].append({"frac": frac, "c": c, "core": cores[0], "h": h,
                                "solved": k, "n": len(oks), "p": k/len(oks),
                                "ci95": [lo, hi],
                                "median_T": float(np.median(arr)),
                                "p90_T": float(np.percentile(arr, 90))})
        print(flush=True)
    (HERE / "core_sweep_results.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {HERE / 'core_sweep_results.json'}")


if __name__ == "__main__":
    main()
