"""Experiment 1 of batch 3: energy ablation on 3-body XOR.

FRAME: calibration

Pre-registered in PREREGISTRATION_3BODY.md (committed d5c16fb78), with the same-day
definition correction recorded there.

Construction: n=126, cyclic 3-body constraints x_i ^ x_{i+1} ^ x_{i+2} = 0 plus one
rank-lifting constraint (0,1,3). 127 constraints, GF(2) rank 125, exactly 2 solutions.

Energies, both verified exactly 0 at the two satisfying corners and >= 1 elsewhere
at n=6:
  E_clause(v) = sum over the 4 clauses of each constraint of 0.5*min(literal defects)
  E_triple(v) = sum over constraints of (1 + v_a v_b v_c)/2
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 126
CHAINS = 200
SWEEPS = 5000
TEMPS = (0.05, 0.1, 0.2, 0.4)
PROP_SD = 0.3

TRIPLES = [(i, (i + 1) % N, (i + 2) % N) for i in range(N)] + [(0, 1, 3)]


def clauses_of(triple):
    out = []
    for assign in itertools.product([0, 1], repeat=3):
        if (assign[0] ^ assign[1] ^ assign[2]) == 0:
            continue
        out.append(tuple((v, 1 if a == 0 else -1) for v, a in zip(triple, assign)))
    return out


CLAUSES = [clauses_of(t) for t in TRIPLES]
# flat clause list with constraint index
FLAT = [(ci, cl) for ci, cls in enumerate(CLAUSES) for cl in cls]
CONS_OF_VAR = [[ci for ci, t in enumerate(TRIPLES) if v in t] for v in range(N)]


def clause_penalty(v, cl):
    d = 1.0 - np.asarray([s for _, s in cl])[None, :] * v[:, [i for i, _ in cl]]
    return 0.5 * d.min(axis=1)


def E_clause_subset(v, cidx):
    """Sum of clause penalties over all clauses of the given constraint indices."""
    tot = np.zeros(v.shape[0])
    for ci in cidx:
        for cl in CLAUSES[ci]:
            tot = tot + clause_penalty(v, cl)
    return tot


def E_triple_subset(v, cidx):
    tot = np.zeros(v.shape[0])
    for ci in cidx:
        a, b, c = TRIPLES[ci]
        tot = tot + (1.0 + v[:, a] * v[:, b] * v[:, c]) / 2.0
    return tot


def accepted(v):
    ok = np.ones(v.shape[0], dtype=bool)
    for a, b, c in TRIPLES:
        ok &= ((v[:, a] > 0).astype(int) + (v[:, b] > 0) + (v[:, c] > 0)) % 2 == 0
    return ok


def run(energy, T, seed, signflip):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (CHAINS, N))
    hit = np.full(CHAINS, -1, dtype=np.int64)
    accepts = trials = 0
    f = E_clause_subset if energy == "clause" else E_triple_subset
    for sweep in range(SWEEPS):
        for i in range(N):
            cidx = CONS_OF_VAR[i]
            old = f(v, cidx)
            save = v[:, i].copy()
            if signflip:
                flip = rng.random(CHAINS) < 0.5
                g = np.clip(save + 0.5 * rng.standard_normal(CHAINS), -1.0, 1.0)
                prop = np.where(flip, -save, g)
            else:
                prop = np.clip(save + PROP_SD * rng.standard_normal(CHAINS), -1.0, 1.0)
            v[:, i] = prop
            dE = f(v, cidx) - old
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
    out = {"n": N, "constraints": len(TRIPLES), "chains": CHAINS,
           "sweeps": SWEEPS, "temps": TEMPS, "rows": []}
    print(f"n={N}, {len(TRIPLES)} 3-body constraints, {len(FLAT)} clauses, "
          f"{CHAINS} chains, {SWEEPS} sweeps")
    for signflip in (False, True):
        arm = "S (sign-flip)" if signflip else "G (Gaussian)"
        print(f"\n=== arm {arm} ===")
        print(f"{'energy':>8} {'T':>6} {'reached':>9} {'p':>6} {'95% CI':>14} "
              f"{'median':>8} {'accept':>7}")
        for energy in ("clause", "triple"):
            for T in TEMPS:
                hit, v, ar = run(energy, T, int(1e6 * T) + 7, signflip)
                k = int((hit >= 0).sum())
                p = k / CHAINS
                lo = max(0.0, p - 1.96 * np.sqrt(p * (1 - p) / CHAINS))
                hi = min(1.0, p + 1.96 * np.sqrt(p * (1 - p) / CHAINS))
                med = int(np.median(hit[hit >= 0])) if k else -1
                print(f"{energy:>8} {T:>6.2f} {k:>4}/{CHAINS:<4} {p:>6.3f} "
                      f"[{lo:.2f},{hi:.2f}] {med:>8} {ar:>7.3f}", flush=True)
                out["rows"].append({"arm": "S" if signflip else "G",
                                    "energy": energy, "T": T, "reached": k,
                                    "chains": CHAINS, "p": p, "ci95": [lo, hi],
                                    "median_sweep": med,
                                    "accept_rate": float(ar)})
    (HERE / "E_3BODY_energy.json").write_text(json.dumps(out, indent=2))
    print("\nwrote E_3BODY_energy.json")


if __name__ == "__main__":
    main()
