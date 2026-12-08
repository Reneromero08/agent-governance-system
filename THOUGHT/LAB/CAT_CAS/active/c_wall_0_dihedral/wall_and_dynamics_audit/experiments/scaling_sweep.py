"""Scaling sweep with every confound from the prior rounds removed.

FRAME: calibration

Fixes applied, each traceable to an audit finding:
  real sizes        parity_cycle_holo (2-literal, n variables), NOT the padded
                    exact_three family whose 2n auxiliaries are provably inert
  independent seeds instance seed depends on (n, alpha, k); never prefix-nested
  random init       independent of the solution, same |v| <= 0.01 magnitude
  matched horizon   the cap is a CONTINUOUS time T, so steps = T/h for every arm
  ground truth      every XORSAT instance is GF(2)-checked; UNSAT rows excluded
  statistics        p_success(cap), median, p90, max, and the count censored
  seeds             20 per cell

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/scaling_sweep.py
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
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
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    parity_cycle_holo,
)

T_MAX = 200.0
SEEDS = 20
HS = (0.002, 0.008)
SIZES = (64, 128, 256)


def xorsat_holo(n, alpha, seed):
    """Random 3-XORSAT as exact 3-CNF. Returns (holo, ground_truth)."""
    from constraint_relational_trace_v1.constraint_holo import (
        ClauseRelation, ConstraintHolo, Literal)

    rng = random.Random(seed)
    m = int(round(alpha * n))
    names = tuple(f"v{i}" for i in range(n))
    clauses = []
    basis = {}
    inconsistent = False
    for _ in range(m):
        a, b, c = rng.sample(range(n), 3)
        parity = rng.randint(0, 1)
        for bits in range(8):
            x, y, z = (bits >> 2) & 1, (bits >> 1) & 1, bits & 1
            if (x ^ y ^ z) == parity:
                continue
            clauses.append(ClauseRelation((
                Literal(names[a], x == 0),
                Literal(names[b], y == 0),
                Literal(names[c], z == 0),
            )))
        mask = (1 << a) | (1 << b) | (1 << c)
        p = parity
        while mask:
            top = mask.bit_length() - 1
            if top in basis:
                bm, bp = basis[top]
                mask ^= bm
                p ^= bp
            else:
                basis[top] = (mask, p)
                break
        if mask == 0 and p == 1:
            inconsistent = True
    rank = len(basis)
    truth = {"rank": rank, "sat": not inconsistent,
             "solutions": 0 if inconsistent else 2 ** (n - rank)}
    return ConstraintHolo.build(names, tuple(clauses)), truth


def one_run(holo, h, init_seed, t_max=T_MAX):
    idx, sgn = arrays(holo)
    rng = np.random.default_rng(init_seed)
    v = rng.uniform(-0.01, 0.01, size=len(holo.variables))
    short = np.ones(len(holo.clauses))
    long = np.ones(len(holo.clauses))
    p = VecParams()
    cap = int(t_max / h)
    for k in range(cap + 1):
        viol = max_violation(idx, sgn, v)
        if viol < 0.5 and accepts(idx, sgn, v):
            return k, True
        v, short, long = step(idx, sgn, v, short, long, p, h)
    return cap, False


def stats(steps, oks, cap):
    """Unconditional statistics with censoring made explicit.

    A previous version reported median/p90/max over SOLVED runs only. When
    p < 1 that is survivorship bias: at p <= 0.5 the true unconditional median
    is at or beyond the cap. Censored runs are included here at their cap value
    and `censored` is reported alongside, so a reader cannot mistake a
    successful-run median for a solve-time median.
    """
    n = len(steps)
    ok = [s for s, o in zip(steps, oks) if o]
    p = len(ok) / n
    lo, hi = wilson(len(ok), n)
    arr = np.array(steps, dtype=float)          # censored runs sit at the cap
    med = float(np.median(arr))
    p90 = float(np.percentile(arr, 90))
    mx = int(arr.max())
    median_is_censored = p <= 0.5
    return {"n": n, "solved": len(ok), "p": p, "ci95": [lo, hi],
            "median_unconditional": med, "p90_unconditional": p90, "max": mx,
            "median_is_censored": median_is_censored,
            "median_of_solvers": float(np.median(ok)) if ok else None,
            "p90_of_solvers": float(np.percentile(ok, 90)) if ok else None,
            "censored": n - len(ok)}


def wilson(k, n, z=1.959963985):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - hw), min(1.0, c + hw))


def main():
    out = {"t_max": T_MAX, "seeds": SEEDS, "family_rows": []}
    print(f"T_MAX={T_MAX} (steps=T/h), {SEEDS} seeds/cell, random init |v|<=0.01")
    print(f"{'family':>22} {'n':>4} {'h':>7} {'steps':>6} {'solved':>7} "
          f"{'p':>6} {'95% CI':>14} {'med':>7} {'p90':>7} {'max':>7}")
    for fam in ("cycle", "xorsat0.6", "xorsat0.9"):
        for n in SIZES:
            for h in HS:
                steps, oks, sat_rows = [], [], 0
                for k in range(SEEDS):
                    if fam == "cycle":
                        holo = parity_cycle_holo(n, 0)
                        truth = {"sat": True}
                    else:
                        alpha = float(fam.replace("xorsat", ""))
                        inst_seed = 7919 * n + 31 * int(alpha * 1000) + k
                        holo, truth = xorsat_holo(n, alpha, inst_seed)
                        if not truth["sat"]:
                            continue
                    sat_rows += 1
                    init_seed = 104729 * k + 13 * n + int(h * 1e6)
                    st, ok = one_run(holo, h, init_seed)
                    steps.append(st)
                    oks.append(ok)
                if not steps:
                    print(f"{fam:>22} {n:>4} {h:>7} {'':>6} {'0 SAT':>7}")
                    continue
                s = stats(steps, oks)
                print(f"{fam:>22} {n:>4} {h:>7.3f} {int(T_MAX/h):>6} "
                      f"{s['solved']:>3}/{s['n']:<3} {s['p']:>6.2f} "
                      f"[{s['ci95'][0]:.2f},{s['ci95'][1]:.2f}] "
                      f"{(int(s['median_unconditional']) if s['median_unconditional'] else 0):>7} "
                      f"{(int(s['p90_unconditional']) if s['p90_unconditional'] else 0):>7} "
                      f"{(s['max'] if s['max'] else 0):>7}", flush=True)
                out["family_rows"].append({"family": fam, "n": n, "h": h,
                                           "sat_instances": sat_rows, **s})
            print(flush=True)
    (HERE / "scaling_sweep_results.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {HERE / 'scaling_sweep_results.json'}")


if __name__ == "__main__":
    main()
