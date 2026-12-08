"""Does the collapse track the cycle FRACTION or an ABSOLUTE cycle length?

FRAME: calibration

n is fixed at 128 in every prior cell, so "collapse at L>=96" and "collapse at
L/n >= 0.75" are the same data and cannot be separated. This varies n at fixed
regime (h=0.002, init scale 0.01, T_MAX=600, same construction, same rank
deficiency of one, same 2 solutions).

Predictions before the run:

  FRACTION hypothesis        n=256 collapses between L=128 and 192
                             n=64  collapses near L=48
  ABSOLUTE hypothesis        n=256 collapses between L=64 and 96
                             n=64  shows no collapse (all L < 96)

Nothing else differs: every cell has n edges, rank n-1, exactly 2 solutions, and
the 2-core equals L.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/n_sweep.py
"""
from __future__ import annotations

import json
import math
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

from finer_L_sweep import build_L, gf2_rank, one, wilson  # noqa: E402
from core_sweep import core_from_edges  # noqa: E402

H = 0.002
SCALE = 0.01
T_MAX = 600.0
CASES = [(64, (16, 32, 48, 64), 10), (256, (64, 96, 128, 160, 192, 256), 8)]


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
    out = {"h": H, "scale": SCALE, "t_max": T_MAX, "cases": []}
    for n, LS, seeds in CASES:
        print(f"\n=== n={n}, h={H}, init={SCALE}, {seeds} seeds, T_MAX={T_MAX} ===")
        print(f"{'L':>5} {'L/n':>6} {'edges':>6} {'rank':>5} {'core':>5} "
              f"{'solved':>8} {'p':>6} {'95% CI':>14}")
        rows = []
        for L in LS:
            oks = []
            core = rank = None
            for s in range(seeds):
                holo, edges = build_L(n, L, seed=31337 + 977 * s + max(L, 3) + n)
                _st, ok, _plat, _tb = one(holo, H, 65537 * s + L + 11 + n,
                                          SCALE, t_max=T_MAX)
                oks.append(ok)
                if s == 0:
                    core = core_from_edges(n, edges)
                    rank = gf2_rank(n, edges)
            k = sum(oks)
            lo, hi = wilson(k, len(oks))
            print(f"{L:>5} {L/n:>6.3f} {n:>6} {rank:>5} {core:>5} "
                  f"{k:>3}/{len(oks):<3} {k/len(oks):>6.2f} [{lo:.2f},{hi:.2f}]",
                  flush=True)
            rows.append({"L": L, "frac": L / n, "n": n, "edges": n, "rank": rank,
                         "solutions": 2 ** (n - rank), "core": core,
                         "solved": k, "trials": len(oks), "p": k / len(oks),
                         "ci95": [lo, hi]})
        # adjacent Fisher tests along the L axis
        print(f"  {'pair':>14} {'test':>22}")
        for i in range(len(rows) - 1):
            a, b = rows[i], rows[i + 1]
            p = fisher(a["solved"], a["trials"] - a["solved"],
                       b["solved"], b["trials"] - b["solved"])
            print(f"  {str(a['L'])+' vs '+str(b['L']):>14} "
                  f"{a['solved']}/{a['trials']} vs {b['solved']}/{b['trials']}"
                  f"  p={p:.4f}")
            rows[i]["p_vs_next"] = p
        out["cases"].append({"n": n, "seeds": seeds, "rows": rows})
    (HERE / "n_sweep_results.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {HERE / 'n_sweep_results.json'}")


if __name__ == "__main__":
    main()
