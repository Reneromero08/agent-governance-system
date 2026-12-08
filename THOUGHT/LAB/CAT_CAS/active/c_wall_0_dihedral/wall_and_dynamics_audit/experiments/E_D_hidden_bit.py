"""Experiment D, corrected: record the assignment AT the moment of acceptance.

FRAME: calibration

Pre-registered in PREREGISTRATION_ABCDE.md. Instance n=128, L=80, k=1, 128 edges,
rank 127, exactly 2 solutions. A hidden bit b designates one witness as correct and
enters no input. Prediction: P(found == b-designated) = 1/2.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E_D_hidden_bit.py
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

from constraint_relational_trace_v1.constraint_holo import ConstraintHolo  # noqa: E402
from constraint_relational_trace_v1.structured_clause_families import (  # noqa: E402
    xor_edge_clauses,
)

N, L = 128, 80
CHAINS, SWEEPS, T = 200, 5000, 0.1

EDGES = [(i, (i + 1) % L) for i in range(L)] + [(j, 0) for j in range(L, N)]
HOLO = ConstraintHolo.build(
    tuple(f"x{i}" for i in range(N)),
    tuple(c for a, b in EDGES for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)))
INDEX = {x: i for i, x in enumerate(HOLO.variables)}
IDX = np.asarray([[INDEX[l.variable] for l in c.literals] for c in HOLO.clauses],
                 dtype=np.int64)
SGN = np.asarray([[1.0 if l.positive else -1.0 for l in c.literals]
                  for c in HOLO.clauses], dtype=float)
M = len(HOLO.clauses)
INC = [[] for _ in range(N)]
for _ci in range(M):
    for _v in set(IDX[_ci].tolist()):
        INC[_v].append(_ci)


def clause_subset(v, clist):
    d = 1.0 - SGN[clist][None, :, :] * v[:, IDX[clist]]
    return (0.5 * d.min(axis=2)).sum(axis=1)


def accepted(v):
    return np.any(SGN[None, :, :] * v[:, IDX] > 0.0, axis=2).all(axis=1)


def main():
    basis = {}
    for a, b in EDGES:
        m = (1 << a) | (1 << b)
        while m:
            t = m.bit_length() - 1
            if t in basis:
                m ^= basis[t]
            else:
                basis[t] = m
                break
    rank = len(basis)
    print(f"n={N}, L={L}, k=1: {len(EDGES)} edges, rank {rank}, "
          f"solutions {2 ** (N - rank)}")

    rng = np.random.default_rng(20261130)
    v = rng.uniform(-0.01, 0.01, (CHAINS, N))
    hit = np.full(CHAINS, -1, dtype=np.int64)
    found = np.full(CHAINS, -1, dtype=np.int8)
    for sweep in range(SWEEPS):
        for i in range(N):
            cl = INC[i]
            old = clause_subset(v, cl)
            save = v[:, i].copy()
            flip = rng.random(CHAINS) < 0.5
            g = np.clip(save + 0.5 * rng.standard_normal(CHAINS), -1.0, 1.0)
            prop = np.where(flip, -save, g)
            v[:, i] = prop
            dE = clause_subset(v, cl) - old
            acc = rng.random(CHAINS) < np.exp(-np.clip(dE, 0.0, None) / T)
            v[:, i] = np.where(acc, prop, save)
        ok = accepted(v)
        new = ok & (hit < 0)
        if new.any():
            s = (v[new] > 0)
            fl = ~s[:, 0]
            s[fl] = ~s[fl]
            found[new] = np.where(s.sum(axis=1) == N, 1, 0)
            hit[new] = sweep
        if (hit >= 0).all():
            break

    solved = hit >= 0
    n = int(solved.sum())
    print(f"chains reaching a witness: {n}/{CHAINS}")
    c1 = int((found[solved] == 1).sum())
    c0 = int((found[solved] == 0).sum())
    print(f"  at acceptance: all-True {c1}, all-False {c0}, mixed {n - c1 - c0}")

    b = rng.integers(0, 2, n)
    match = int((found[solved] == b).sum())
    p = match / n
    z = 1.959963985
    d = 1 + z * z / n
    ctr = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    lo, hi = max(0.0, ctr - hw), min(1.0, ctr + hw)
    print(f"  P(found == b-designated) = {match}/{n} = {p:.4f}  "
          f"95% CI [{lo:.3f},{hi:.3f}]")
    print(f"  interval contains 1/2: {lo <= 0.5 <= hi}")

    (HERE / "E_D_hidden_bit.json").write_text(json.dumps(
        {"n": N, "L": L, "k": 1, "chains": CHAINS, "solved": n,
         "all_true": c1, "all_false": c0, "mixed": n - c1 - c0,
         "p_match": p, "ci95": [lo, hi],
         "interval_contains_half": bool(lo <= 0.5 <= hi)}, indent=2))
    print("wrote E_D_hidden_bit.json")


if __name__ == "__main__":
    main()
