"""E5: is the arity/size decay a horizon artifact?

FRAME: calibration

The ladder in RESULTS_BATCH4.md compared 2-, 3- and 4-body instances at n=126/128/252 with
every arm capped at 5,000 sweeps. That is confound class 3.4 of the methods paper --
truncation near the success horizon -- applied to the paper's own central claim. A larger
instance may simply need more sweeps.

Pre-registered before the run.

Hypothesis
  E4's size decay (n=126 0.095 -> n=252 0.010 at 3-body) is at least partly a truncation
  artifact: the 5,000-sweep budget is too short at n=252.

Prediction if artifact
  p(hit by 40,000 sweeps) at n=252 is at least 0.05, and a substantial share of first hits
  arrive after sweep 5,000.

Prediction if the size effect is real
  p(hit by 40,000) stays near 0.01-0.02; first-hit mass is concentrated before 5,000.

Falsifier of the artifact hypothesis
  p(hit by 40,000) < 0.03 at n=252.

Decision rule
  artifact confirmed  -> withdraw "about 10x per doubling" as a size law; restate as a
                         horizon effect, and re-run the arity ladder at a matched
                         per-coordinate effective horizon before any arity claim.
  artifact rejected   -> the size effect survives a 8x longer budget; keep E4 and say so.

Design
  cyclic 3-XOR x_i ^ x_{i+1} ^ x_{i+2} = 0, i = 0..n-1, plus one rank-lifting
  constraint x_0 ^ x_1 ^ x_3 = 0. For n divisible by 3 the cyclic family has a
  two-dimensional kernel (period-3 sequences), so rank n-2 and 4 solutions; the extra
  constraint cuts the kernel to 1, giving rank n-1 and exactly 2 solutions. This matches
  the n=126 construction used in the earlier 3-body work.
  arm S (sign-flip proposals), T = 0.2, 200 chains, clause energy, systematic scan.
  One long run per n; first-hit sweep recorded per chain, so the survival curve at every
  horizon comes from the same run.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T = 0.2
PROP_SD = 0.5
CHECKPOINTS = (1000, 2000, 5000, 10000, 20000, 40000, 80000)


def build(n):
    triples = [(i, (i + 1) % n, (i + 2) % n) for i in range(n)]
    triples.append((0, 1, 3))
    clauses = []
    for q in triples:
        cl = []
        for a in itertools.product([0, 1], repeat=3):
            # A clause generated from assignment a is violated when v matches a, so the
            # formula excludes every assignment it generates a clause for. The formula is
            # even parity, so the clauses are generated from the ODD assignments and the
            # satisfying corners are the even ones, which is what accepted() checks.
            # The first version of this script had this inverted and measured the
            # complement of the solution set; the n=6 self-check below now prevents it.
            if (a[0] ^ a[1] ^ a[2]) == 0:
                continue
            cl.append(tuple((v, 1 if x == 0 else -1) for v, x in zip(q, a)))
        clauses.append(cl)
    cons = [[ci for ci, q in enumerate(triples) if v in q] for v in range(n)]
    return triples, clauses, cons


def clause_penalty(v, cl):
    idxs = [i for i, _ in cl]
    sg = np.asarray([s for _, s in cl])[None, :]
    d = 1.0 - sg * v[:, idxs]
    return 0.5 * d.min(axis=1)


def energy_subset(v, clauses, cidx):
    tot = np.zeros(v.shape[0])
    for ci in cidx:
        for cl in clauses[ci]:
            tot = tot + clause_penalty(v, cl)
    return tot


def accepted_mask(v, triples):
    ok = np.ones(v.shape[0], dtype=bool)
    for q in triples:
        s = np.zeros(v.shape[0], dtype=np.int64)
        for idx in q:
            s += (v[:, idx] > 0)
        ok &= (s % 2) == 0
    return ok


def gf2_rank(n, triples):
    rows = []
    for q in triples:
        r = 0
        for i in q:
            r ^= 1 << i
        rows.append(r)
    rank = 0
    for col in range(n):
        bit = 1 << col
        piv = next((r for r in range(rank, len(rows)) if rows[r] & bit), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        for r in range(len(rows)):
            if r != rank and rows[r] & bit:
                rows[r] ^= rows[rank]
        rank += 1
    return rank


def run(n, chains, sweeps, seed):
    triples, clauses, cons = build(n)
    rng = np.random.default_rng(seed)
    v = rng.uniform(-0.01, 0.01, (chains, n))
    hit = np.full(chains, -1, dtype=np.int64)
    for sweep in range(sweeps):
        for i in range(n):
            cidx = cons[i]
            old = energy_subset(v, clauses, cidx)
            save = v[:, i].copy()
            flip = rng.random(chains) < 0.5
            g = np.clip(save + PROP_SD * rng.standard_normal(chains), -1.0, 1.0)
            prop = np.where(flip, -save, g)
            v[:, i] = prop
            dE = energy_subset(v, clauses, cidx) - old
            acc = rng.random(chains) < np.exp(-np.clip(dE, 0.0, None) / T)
            v[:, i] = np.where(acc, prop, save)
        good = accepted_mask(v, triples)
        new = good & (hit < 0)
        hit[new] = sweep + 1
        if (hit >= 0).all():
            break
    return triples, hit


def self_check():
    """At n=6, the energy-zero corners and the accepted corners must be the same set.

    This is the check that the first run of this script did not have. It caught a parity
    inversion that made accepted() select the complement of the solution set.
    """
    triples, clauses, _ = build(6)
    zeros, accepted = set(), set()
    for x in itertools.product([0, 1], repeat=6):
        v = np.array([[1.0 if b else -1.0 for b in x]])
        e = 0.0
        for ci in range(len(triples)):
            for cl in clauses[ci]:
                idx = [i for i, _ in cl]
                sg = np.asarray([s for _, s in cl])
                e += 0.5 * float((1.0 - sg * v[0, idx]).min())
        if e == 0.0:
            zeros.add(x)
        if bool(accepted_mask(v, triples)[0]):
            accepted.add(x)
    assert zeros == accepted, (
        f"parity self-check failed at n=6: {len(zeros)} energy-zero corners, "
        f"{len(accepted)} accepted, overlap {len(zeros & accepted)}")
    assert len(zeros) == 2, f"expected 2 solutions at n=6, got {len(zeros)}"
    print(f"self-check n=6: {len(zeros)} energy-zero corners, all accepted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=252)
    ap.add_argument("--chains", type=int, default=200)
    ap.add_argument("--sweeps", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()

    triples, clauses, _ = build(a.n)
    rank = gf2_rank(a.n, triples)
    self_check()
    print(f"n={a.n}, {len(triples)} 3-XOR constraints, GF(2) rank {rank}, "
          f"{2 ** (a.n - rank)} solutions")
    assert (a.n - rank) == 1, "expected exactly 2 solutions"

    print(f"arm S, T={T}, {a.chains} chains, {a.sweeps} sweeps, clause energy")
    triples, hit = run(a.n, a.chains, a.sweeps, a.seed)
    ok = hit >= 0
    print(f"\n{'horizon':>8} {'solved':>10} {'p':>7} {'95% CI':>15}")
    rows = []
    for h in CHECKPOINTS:
        if h > a.sweeps:
            continue
        k = int((ok & (hit <= h)).sum())
        p = k / a.chains
        lo = max(0.0, p - 1.96 * np.sqrt(p * (1 - p) / a.chains))
        hi = min(1.0, p + 1.96 * np.sqrt(p * (1 - p) / a.chains))
        rows.append({"horizon": h, "solved": k, "chains": a.chains, "p": p,
                     "ci95": [lo, hi]})
        print(f"{h:>8} {k:>4}/{a.chains:<5} {p:>7.3f} [{lo:.3f},{hi:.3f}]")

    late = int((ok & (hit > 5000)).sum())
    print(f"\nfirst hits after sweep 5000: {late}/{a.chains} = {late / a.chains:.3f}")
    if ok.any():
        print(f"median first-hit sweep (among hits): {int(np.median(hit[ok]))}")

    out = {"n": a.n, "constraints": len(triples), "rank": rank,
           "solutions": 2 ** (a.n - rank), "arm": "S", "T": T,
           "chains": a.chains, "sweeps": a.sweeps, "seed": a.seed,
           "rows": rows, "late_hits": late,
           "median_hit": int(np.median(hit[ok])) if ok.any() else None,
           "hit_times": [int(x) for x in hit]}
    tag = f"n{a.n}_s{a.sweeps}"
    (HERE / f"E5_horizon_{tag}.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote E5_horizon_{tag}.json")


if __name__ == "__main__":
    main()
