"""Finer L sweep: locate the peak, and test whether it is structural or dynamical.

FRAME: calibration

Family: n=128, every cell has 128 edges, GF(2) rank 127, exactly 2 solutions.
Only the cycle length L varies. L=2 is a doubled edge (degenerate, flagged).

Arms:
  A  h=0.002, init scale 0.01, 10 seeds   (primary)
  B  h=0.008, init scale 0.01,  8 seeds   (does the peak move with h?)
  C  h=0.002, init scale 0.10,  6 seeds   (does the peak move with init scale?)

Diagnostics per run, not just success:
  plateau   median max-violation over the first 1000 steps
  t_break   first step with max-violation < 0.45, else None (never departs)

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/finer_L_sweep.py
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
from core_sweep import core_from_edges  # noqa: E402

N = 128
T_MAX = 600.0
LS = (2, 3, 4, 8, 16, 24, 32, 48, 64, 96, 128)
ARMS = [(0.002, 0.01, 10, "A"), (0.008, 0.01, 8, "B"), (0.002, 0.10, 6, "C")]


def build_L(n, L, seed):
    rng = random.Random(seed)
    names = list(range(n))
    rng.shuffle(names)
    edges = []
    if L >= 3:
        cyc = names[:L]
        rng.shuffle(cyc)
        for i in range(L):
            edges.append((cyc[i], cyc[(i + 1) % L]))
        start = L
    else:
        start = 1
    for j in range(start, n):
        edges.append((names[j], names[rng.randrange(j)]))
    if L == 2:
        edges.append(edges[rng.randrange(len(edges))])       # doubled edge
    holo = ConstraintHolo.build(
        tuple(f"x{i}" for i in range(n)),
        tuple(c for a, b in edges for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)),
    )
    return holo, edges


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


def one(holo, h, init_seed, scale, t_max=T_MAX):
    idx, sgn = arrays(holo)
    rng = np.random.default_rng(init_seed)
    v = rng.uniform(-scale, scale, len(holo.variables))
    short = np.ones(len(holo.clauses))
    long = np.ones(len(holo.clauses))
    p = VecParams()
    cap = int(t_max / h)
    early = []
    t_break = None
    for k in range(cap + 1):
        viol = max_violation(idx, sgn, v)
        if k < 1000:
            early.append(viol)
        if t_break is None and viol < 0.45:
            t_break = k
        if viol < 0.5 and accepts(idx, sgn, v):
            return k, True, float(np.median(early)), t_break
        v, short, long = step(idx, sgn, v, short, long, p, h)
    return cap, False, float(np.median(early)), t_break


def wilson(k, m, z=1.959963985):
    if m == 0:
        return 0.0, 1.0
    pp = k / m
    d = 1 + z * z / m
    c = (pp + z * z / (2 * m)) / d
    hw = z * math.sqrt(pp * (1 - pp) / m + z * z / (4 * m * m)) / d
    return max(0.0, c - hw), min(1.0, c + hw)


def fisher(a, b, c, d):
    from math import comb
    n = a + b + c + d
    r1 = a + b
    c1 = a + c
    if n == 0:
        return 1.0

    def p(k):
        return comb(c1, k) * comb(n - c1, r1 - k) / comb(n, r1)

    obs = p(a)
    lo = max(0, r1 - (n - c1))
    hi = min(r1, c1)
    return sum(p(k) for k in range(lo, hi + 1) if p(k) <= obs * (1 + 1e-9))


def main():
    out = {"n": N, "t_max": T_MAX, "arms": []}
    for h, scale, seeds, tag in ARMS:
        print(f"\n=== arm {tag}: h={h}, init scale={scale}, {seeds} seeds, "
              f"T_MAX={T_MAX} ===")
        print(f"{'L':>4} {'core':>5} {'solved':>8} {'p':>6} {'95% CI':>14} "
              f"{'plateau':>8} {'t_break':>8} {'p vs L=32':>10}")
        rows = []
        ref = None
        for L in LS:
            oks, plats, breaks = [], [], []
            for s in range(seeds):
                holo, edges = build_L(N, L, seed=31337 + 977 * s + max(L, 3))
                st, ok, plat, tb = one(holo, h, 65537 * s + L + 11, scale)
                oks.append(ok)
                plats.append(plat)
                breaks.append(tb)
                if s == 0:
                    core = core_from_edges(N, edges)
                    rank = gf2_rank(N, edges)
            k = sum(oks)
            lo, hi = wilson(k, len(oks))
            if L == 32:
                ref = (k, len(oks))
            fp = fisher(k, len(oks) - k, ref[0], ref[1] - ref[0]) if ref else None
            brk = [b for b in breaks if b is not None]
            print(f"{L:>4} {core:>5} {k:>3}/{len(oks):<3} {k/len(oks):>6.2f} "
                  f"[{lo:.2f},{hi:.2f}] {np.median(plats):>8.4f} "
                  f"{(int(np.median(brk)) if brk else -1):>8} "
                  f"{(f'{fp:.4f}' if fp is not None else '-'):>10}", flush=True)
            rows.append({"L": L, "core": core, "rank": rank, "solutions": 2**(N-rank),
                         "solved": k, "n": len(oks), "p": k/len(oks),
                         "ci95": [lo, hi],
                         "plateau_median": float(np.median(plats)),
                         "t_break_median": (float(np.median(brk)) if brk else None),
                         "p_vs_L32": fp})
        out["arms"].append({"tag": tag, "h": h, "init_scale": scale,
                            "seeds": seeds, "rows": rows})
    (HERE / "finer_L_sweep_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {HERE / 'finer_L_sweep_results.json'}")


if __name__ == "__main__":
    main()
