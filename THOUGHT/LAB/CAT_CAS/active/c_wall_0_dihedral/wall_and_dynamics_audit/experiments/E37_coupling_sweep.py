"""E37: the coupling-point law at a second L and a second n.

FRAME: calibration

CONSTRUCTION INPUTS: n, L, h, seed. The attachment rule and the flow are E_B's,
unchanged, so the only new variable is the cell size.

VERIFICATION INPUTS: edges = n, rank = n-1, 2-core = L, exactly two solutions; the
shape of p(h). Pre-registered in goals/PREREGISTRATION_TASK3.md.

Execution is one process per (cell, h, seed) job. Same instances, same seeds, same
flow as the sequential version; only wall-clock strategy is parallel.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E37_coupling_sweep.py
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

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
sys.path.insert(0, str(_cc_root() / "baselines/b08_phase_bm_reference/exp50_root/"
                         "50_6_fixed_point_substrate/14_noncollapse_frontier"))

from E_B_coupling_replication import build, core2, fisher, gf2_rank, run  # noqa: E402

CELLS = ((128, 96, 12), (256, 160, 10))
HS = (1, 2, 4, 8, 16, 32, 48)


def one_job(job):
    n, L, h, s = job
    holo, edges = build(n, L, h, seed=777 + 977 * s + n + h)
    steps, ok = run(holo, seed=555 + 131 * s + n + h)
    return {"n": n, "L": L, "h": h, "seed": s, "edges": len(edges),
            "rank": gf2_rank(n, edges), "core": core2(n, edges),
            "ok": bool(ok), "steps": int(steps)}


def main():
    jobs = [(n, L, h, s) for n, L, seeds in CELLS for h in HS
            for s in range(seeds)]
    print(f"E37  {len(jobs)} jobs, {os.cpu_count()} cores")
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 1) as ex:
        results = list(ex.map(one_job, jobs))

    out = {"cells": [], "hs": list(HS)}
    checks = []
    print("=" * 78)
    print("E37  THE COUPLING-POINT LAW AT A SECOND L AND A SECOND n")
    print("=" * 78)
    for n, L, seeds in CELLS:
        print(f"\ncell n={n} L={L}, {seeds} seeds, h in {HS}")
        print(f"  {'h':>4} {'edges':>6} {'rank':>5} {'core':>5} {'solved':>8}"
              f" {'p':>7} {'95% CI':>16}")
        cell_rows = []
        rates = {}
        for h in HS:
            rs = [r for r in results if r["n"] == n and r["h"] == h]
            solved = sum(1 for r in rs if r["ok"])
            rate = solved / len(rs)
            lo = max(0.0, rate - 1.96 * (rate * (1 - rate) / len(rs)) ** 0.5)
            hi = min(1.0, rate + 1.96 * (rate * (1 - rate) / len(rs)) ** 0.5)
            rank = rs[0]["rank"]
            core = rs[0]["core"]
            edges = rs[0]["edges"]
            print(f"  {h:>4} {edges:>6} {rank:>5} {core:>5}"
                  f" {solved:>3}/{len(rs):<3} {rate:>7.2f} [{lo:.2f},{hi:.2f}]",
                  flush=True)
            rates[h] = rate
            cell_rows.append({"n": n, "L": L, "h": h, "edges": edges,
                              "rank": rank, "core": core, "solved": solved,
                              "trials": len(rs), "p": rate, "ci95": [lo, hi],
                              "steps_mean": float(sum(r["steps"] for r in rs)
                                                  / len(rs))})
            checks.append((f"n={n} L={L} h={h}: edges = n", edges == n))
            checks.append((f"n={n} L={L} h={h}: rank = n-1", rank == n - 1))
            checks.append((f"n={n} L={L} h={h}: 2-core = L", core == L))

        a = sum(1 for r in results if r["n"] == n and r["h"] == 1 and r["ok"])
        b = seeds - a
        c = sum(1 for r in results if r["n"] == n and r["h"] == 48 and r["ok"])
        dd = seeds - c
        pval = fisher(a, b, c, dd)
        diff = rates[1] - rates[48]
        low = [rates[h] for h in (1, 2, 4, 8)]
        high = [rates[h] for h in (16, 32, 48)]
        shape = min(low) > max(high)
        print(f"\n  p(1) - p(48) = {diff:+.3f}   Fisher p = {pval:.3e}")
        print(f"  p(h<=8) min {min(low):.2f} > p(h>=16) max {max(high):.2f}:"
              f" {shape}")
        checks.append((f"n={n} L={L}: endpoint difference > 0.5", diff > 0.5))
        checks.append((f"n={n} L={L}: Fisher p < 0.05", pval < 0.05))
        checks.append((f"n={n} L={L}: inverted-U shape", shape))
        out["cells"].append({"n": n, "L": L, "seeds": seeds,
                             "rows": cell_rows, "diff": diff,
                             "fisher": pval, "shape": shape})

    failed = [name for name, ok in checks if not ok]
    print("\n" + "=" * 78)
    if failed:
        print(f"RESULT  {len(failed)} of {len(checks)} checks failed")
        for name in failed:
            print(f"  - {name}")
        print("  the law does not replicate as an inverted U in h at these cells.")
    else:
        print(f"PASS  {len(checks)} checks")
        print("  the inverted U replicates at both new cells.")
    print("=" * 78)
    out["checks"] = [{"name": x, "pass": bool(ok)} for x, ok in checks]
    out["pass"] = not failed
    (HERE / "E37_coupling_sweep.json").write_text(json.dumps(out, indent=2))
    print("wrote E37_coupling_sweep.json")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
