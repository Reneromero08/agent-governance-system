"""Experiment A2: same as A but with sign-flip proposals, per PREREGISTRATION_A2.md.

FRAME: calibration

A's Gaussian proposals (sd 0.3 on [-1,1]) cannot change the sign of a coordinate whose
magnitude exceeds 0.3, so sign changes required a multi-step random walk that the
energetic cost forbids at low temperature. This arm makes sign changes a single proposal.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E_A2_signflip.py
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

from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    xor_edge_clauses,
)

N = 128
CHAINS = 200
SWEEPS = 5000
TEMPS = (0.05, 0.1, 0.2, 0.4)

_holo_edges = [(i, (i + 1) % N) for i in range(N)]
_holo = ConstraintHolo.build(
    tuple(f"x{i}" for i in range(N)),
    tuple(c for a, b in _holo_edges for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)))
_index = {x: i for i, x in enumerate(_holo.variables)}
IDX = np.asarray([[_index[l.variable] for l in c.literals] for c in _holo.clauses],
                 dtype=np.int64)
SGN = np.asarray([[1.0 if l.positive else -1.0 for l in c.literals]
                  for c in _holo.clauses], dtype=float)
M = len(_holo.clauses)
INC = [[] for _ in range(N)]
for _ci in range(M):
    for _v in IDX[_ci]:
        if _ci not in INC[_v]:
            INC[_v].append(_ci)


def clause_subset(v, clist):
    d = 1.0 - SGN[clist][None, :, :] * v[:, IDX[clist]]
    return (0.5 * d.min(axis=2)).sum(axis=1)


def pair_subset(v, elist):
    tot = np.zeros(v.shape[0])
    for a, b in elist:
        tot = tot + (1.0 - v[:, a] * v[:, b]) / 2.0
    return tot


def incident(i):
    return [(i, (i + 1) % N), ((i - 1) % N, i)]


def accepted(v):
    return np.any(SGN[None, :, :] * v[:, IDX] > 0.0, axis=2).all(axis=1)


def run(energy, T, seed):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (CHAINS, N))
    hit = np.full(CHAINS, -1, dtype=np.int64)
    accepts = 0
    trials = 0
    for sweep in range(SWEEPS):
        for i in range(N):
            if energy == "clause":
                cl = INC[i]
                old = clause_subset(v, cl)
            else:
                el = incident(i)
                old = pair_subset(v, el)
            save = v[:, i].copy()
            flip = rng.random(CHAINS) < 0.5
            gauss = np.clip(save + 0.5 * rng.standard_normal(CHAINS), -1.0, 1.0)
            prop = np.where(flip, -save, gauss)
            v[:, i] = prop
            if energy == "clause":
                new = clause_subset(v, cl)
            else:
                new = pair_subset(v, el)
            dE = new - old
            acc = rng.random(CHAINS) < np.exp(-np.clip(dE, 0.0, None) / T)
            v[:, i] = np.where(acc, prop, save)
            accepts += int(acc.sum())
            trials += CHAINS
        ok = accepted(v)
        newly = ok & (hit < 0)
        hit[newly] = sweep
        if (hit >= 0).all():
            break
    return hit, v, accepts / trials


def main():
    out = {"n": N, "chains": CHAINS, "sweeps": SWEEPS, "temps": TEMPS,
           "proposal": "sign-flip 0.5 | gaussian sd 0.5 0.5", "rows": []}
    print(f"n={N}, {CHAINS} chains, {SWEEPS} sweeps, sign-flip + gaussian proposals")
    print(f"{'energy':>8} {'T':>6} {'reached':>9} {'p':>6} {'95% CI':>14} "
          f"{'median sweep':>13} {'accept rate':>12}")
    for energy in ("clause", "pair"):
        for T in TEMPS:
            hit, v, ar = run(energy, T, seed=int(1e6 * T) + 7)
            k = int((hit >= 0).sum())
            p = k / CHAINS
            lo = max(0.0, p - 1.96 * np.sqrt(p * (1 - p) / CHAINS))
            hi = min(1.0, p + 1.96 * np.sqrt(p * (1 - p) / CHAINS))
            med = int(np.median(hit[hit >= 0])) if k else -1
            print(f"{energy:>8} {T:>6.2f} {k:>4}/{CHAINS:<4} {p:>6.3f} "
                  f"[{lo:.2f},{hi:.2f}] {med:>13} {ar:>12.3f}", flush=True)
            out["rows"].append({"energy": energy, "T": T, "reached": k,
                                "chains": CHAINS, "p": p, "ci95": [lo, hi],
                                "median_sweep": med, "accept_rate": float(ar)})
    (HERE / "E_A2_signflip.json").write_text(json.dumps(out, indent=2))
    print("\nwrote E_A2_signflip.json")


if __name__ == "__main__":
    main()
