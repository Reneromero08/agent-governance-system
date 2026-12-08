"""Experiment A: energy ablation at fixed state space and update rule.

FRAME: calibration

Pre-registered in PREREGISTRATION_ABCDE.md.

One sampler, two energies:
  state space   v in [-1,1]^n, continuous, both arms
  sampler       systematic-scan single-site Metropolis, Gaussian proposals,
                common random numbers (same seeds, same proposals) across arms
  E_clause      sum_j 0.5 * min_k (1 - sign_jk v_ijk)
  E_pair        sum_edges (1 - v_i v_j)/2

Both are minimised exactly at v = all +1 and all -1, verified by brute force at n=8
before this was run (2 of 256 corners accepted, energy exactly 0 at both).

Prediction: E_pair reaches a witness at some temperature while E_clause does not.

CARRIER: software_orbit
REPRO: python3 active/c_wall_0_dihedral/wall_and_dynamics_audit/experiments/E_A_energy_ablation.py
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
PROP_SD = 0.3


def build(n):
    edges = [(i, (i + 1) % n) for i in range(n)]
    holo = ConstraintHolo.build(
        tuple(f"x{i}" for i in range(n)),
        tuple(c for a, b in edges for c in xor_edge_clauses(f"x{a}", f"x{b}", 0)))
    index = {x: i for i, x in enumerate(holo.variables)}
    idx = np.asarray([[index[l.variable] for l in c.literals] for c in holo.clauses],
                     dtype=np.int64)
    sgn = np.asarray([[1.0 if l.positive else -1.0 for l in c.literals]
                      for c in holo.clauses], dtype=float)
    inc = [[] for _ in range(n)]
    for ci in range(len(holo.clauses)):
        for v in idx[ci]:
            if ci not in inc[v]:
                inc[v].append(ci)
    return holo, edges, idx, sgn, inc


holo, edges, idx, sgn, inc = build(N)
M = len(holo.clauses)


def clause_subset(v, clist):
    d = 1.0 - sgn[clist][None, :, :] * v[:, idx[clist]]
    return (0.5 * d.min(axis=2)).sum(axis=1)


def pair_subset(v, elist):
    tot = np.zeros(v.shape[0])
    for a, b in elist:
        tot = tot + (1.0 - v[:, a] * v[:, b]) / 2.0
    return tot


def incident_edges(i, n):
    return [(i, (i + 1) % n), ((i - 1) % n, i)]


def accepted(v):
    return np.any(sgn[None, :, :] * v[:, idx] > 0.0, axis=2).all(axis=1)


def run(energy, T, seed):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (CHAINS, N))
    hit = np.full(CHAINS, -1, dtype=np.int64)
    all_edges = edges
    for sweep in range(SWEEPS):
        for i in range(N):
            if energy == "clause":
                cl = inc[i]
                old = clause_subset(v, cl)
                prop = np.clip(v[:, i] + PROP_SD * rng.standard_normal(CHAINS), -1.0, 1.0)
                save = v[:, i].copy()
                v[:, i] = prop
                new = clause_subset(v, cl)
                dE = new - old
            else:
                el = incident_edges(i, N)
                old = pair_subset(v, el)
                prop = np.clip(v[:, i] + PROP_SD * rng.standard_normal(CHAINS), -1.0, 1.0)
                save = v[:, i].copy()
                v[:, i] = prop
                new = pair_subset(v, el)
                dE = new - old
            acc = rng.random(CHAINS) < np.exp(-np.clip(dE, 0, None) / T)
            keep = prop
            v[:, i] = np.where(acc, keep, save)
            if sweep > 0:
                pass
        ok = accepted(v)
        newly = ok & (hit < 0)
        hit[newly] = sweep
        if (hit >= 0).all():
            break
    return hit, v


def main():
    out = {"n": N, "chains": CHAINS, "sweeps": SWEEPS, "temps": TEMPS,
           "prop_sd": PROP_SD, "rows": []}
    print(f"n={N}, {CHAINS} chains, {SWEEPS} sweeps, proposal sd {PROP_SD}")
    print(f"{'energy':>8} {'T':>6} {'reached':>9} {'p':>6} {'95% CI':>14} "
          f"{'median sweep':>13} {'final E/chain':>14}")
    for energy in ("clause", "pair"):
        for T in TEMPS:
            hit = None
            v = None
            # common random numbers: same seed for both energies
            hit, v = run(energy, T, seed=int(1e6 * T) + 7)
            k = int((hit >= 0).sum())
            p = k / CHAINS
            lo = max(0.0, p - 1.96 * np.sqrt(p * (1 - p) / CHAINS))
            hi = min(1.0, p + 1.96 * np.sqrt(p * (1 - p) / CHAINS))
            if energy == "clause":
                E = clause_subset(v, list(range(M))).mean()
            else:
                E = pair_subset(v, edges).mean()
            med = int(np.median(hit[hit >= 0])) if k else -1
            print(f"{energy:>8} {T:>6.2f} {k:>4}/{CHAINS:<4} {p:>6.3f} "
                  f"[{lo:.2f},{hi:.2f}] {med:>13} {E:>14.4f}", flush=True)
            out["rows"].append({"energy": energy, "T": T, "reached": k,
                                "chains": CHAINS, "p": p, "ci95": [lo, hi],
                                "median_sweep": med, "final_energy": float(E)})
    (HERE / "E_A_energy_ablation.json").write_text(json.dumps(out, indent=2))
    print("\nwrote E_A_energy_ablation.json")


if __name__ == "__main__":
    main()
