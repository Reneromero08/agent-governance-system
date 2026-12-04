"""E3: 4-body arity point at n=128.

FRAME: calibration

Verified construction: cyclic 4-XOR {i,i+1,i+2,i+3} plus two rank-lifting constraints
(0,1,2,4) and (0,1,2,5). 130 constraints, GF(2) rank 127, exactly 2 solutions.

Energy sign alternates with arity. For even arity, even parity of positives means an even
number of negatives, so the product v_a v_b v_c v_d is +1 on satisfying assignments and the
energy is (1 - P)/2. Verified at n=8: 0 on satisfying, minimum 1.0 elsewhere. The (1 + P)/2
form is wrong for even arity, giving 10.0 on satisfying corners.

T grid is {0.1, 0.2, 0.4}: 0.05 is dropped relative to the 3-body grid because 3-body found
nothing there and 4-body costs about 2.5x per site update.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N = 128
CHAINS, SWEEPS = 200, 5000
TEMPS = (0.1, 0.2, 0.4)
TRIPLES = [(i, (i + 1) % N, (i + 2) % N, (i + 3) % N) for i in range(N)]
TRIPLES += [(0, 1, 2, 4), (0, 1, 2, 5)]
PROP_SD = 0.3


def clauses_of(q):
    out = []
    for a in itertools.product([0, 1], repeat=4):
        if (a[0] ^ a[1] ^ a[2] ^ a[3]) == 0:
            continue
        out.append(tuple((v, 1 if x == 0 else -1) for v, x in zip(q, a)))
    return out


CLAUSES = [clauses_of(t) for t in TRIPLES]
CONS_OF_VAR = [[ci for ci, t in enumerate(TRIPLES) if v in t] for v in range(N)]


def clause_penalty(v, cl):
    idxs = [i for i, _ in cl]
    sg = np.asarray([s for _, s in cl])[None, :]
    d = 1.0 - sg * v[:, idxs]
    return 0.5 * d.min(axis=1)


def E_clause_subset(v, cidx):
    tot = np.zeros(v.shape[0])
    for ci in cidx:
        for cl in CLAUSES[ci]:
            tot = tot + clause_penalty(v, cl)
    return tot


def E_quad_subset(v, cidx):
    tot = np.zeros(v.shape[0])
    for ci in cidx:
        a, b, c, d = TRIPLES[ci]
        tot = tot + (1.0 - v[:, a] * v[:, b] * v[:, c] * v[:, d]) / 2.0
    return tot


def accepted(v):
    ok = np.ones(v.shape[0], dtype=bool)
    for q in TRIPLES:
        s = (v[:, q[0]] > 0).astype(int)
        for k in range(1, 4):
            s = s + (v[:, q[k]] > 0)
        ok &= (s % 2) == 0
    return ok


def run(energy, T, seed, signflip):
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (CHAINS, N))
    hit = np.full(CHAINS, -1, dtype=np.int64)
    f = E_clause_subset if energy == "clause" else E_quad_subset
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
        good = accepted(v)
        new = good & (hit < 0)
        hit[new] = sweep
        if (hit >= 0).all():
            break
    return hit


def main():
    print(f"n={N}, {len(TRIPLES)} 4-body constraints, {sum(len(c) for c in CLAUSES)} "
          f"clauses, {CHAINS} chains, {SWEEPS} sweeps")
    out = {"n": N, "constraints": len(TRIPLES), "chains": CHAINS,
           "temps": TEMPS, "rows": []}
    for signflip in (False, True):
        print(f"\n=== arm {'S (sign-flip)' if signflip else 'G (Gaussian)'} ===")
        print(f"{'energy':>8} {'T':>6} {'reached':>9} {'p':>6} {'95% CI':>14}")
        for energy in ("clause", "quad"):
            for T in TEMPS:
                hit = run(energy, T, int(1e6 * T) + 7, signflip)
                k = int((hit >= 0).sum())
                p = k / CHAINS
                lo = max(0.0, p - 1.96 * np.sqrt(p * (1 - p) / CHAINS))
                hi = min(1.0, p + 1.96 * np.sqrt(p * (1 - p) / CHAINS))
                print(f"{energy:>8} {T:>6.2f} {k:>4}/{CHAINS:<4} {p:>6.3f} "
                      f"[{lo:.2f},{hi:.2f}]", flush=True)
                out["rows"].append({"arm": "S" if signflip else "G",
                                    "energy": energy, "T": T, "reached": k,
                                    "chains": CHAINS, "p": p, "ci95": [lo, hi]})
    (HERE / "E3_4BODY_energy.json").write_text(json.dumps(out, indent=2))
    print("\nwrote E3_4BODY_energy.json")


if __name__ == "__main__":
    main()
