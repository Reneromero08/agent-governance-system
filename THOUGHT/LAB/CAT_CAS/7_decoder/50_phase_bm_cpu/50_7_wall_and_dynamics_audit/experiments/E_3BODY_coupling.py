"""Experiment 2 of batch 3: coupling structure on the 3-body family.

FRAME: calibration

Pre-registered in PREREGISTRATION_3BODY.md.

Construction: n=126. Core of L=78 nodes carrying 3-body cyclic constraints
x_i ^ x_{i+1} ^ x_{i+2} = 0 plus the rank-lifting constraint (0,1,3): 79 constraints,
rank 77, 2 solutions. Then 48 soft nodes attached by 2-body XOR=0 edges to k distinct
core nodes. Total 126 variables, 127 constraints, rank 125, 2 solutions at k=1
(verified by GF(2) elimination).

Sampler: single-site Metropolis with sign-flip proposals (arm S), T=0.2, the only
temperature at which the 3-body energy ablation produced any solves.

Note on comparability: the 2-body coupling result (experiment B) used the gradient
flow, not a sampler. This test is therefore a WITHIN-arity comparison (k=1 versus
k=48 at 3-body), which is what the question needs, and is not directly comparable to
B's magnitudes.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N, L = 126, 78
SOFT = N - L
CHAINS = 50
SEEDS = 20          # paper numbers: 20 seeds x 50 chains x 5000 sweeps, run as two
SWEEPS = 5000       # invocations because the first attempt timed out
T = 0.2
# defaults for one-invocation reproduction; override with the flags in __main__
DEFAULT_BOTH_SEEDS = 10
DEFAULT_BOTH_SWEEPS = 3000


def build(k, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(N)
    core = order[:L]
    soft = order[L:]
    triples = [(int(core[i]), int(core[(i + 1) % L]), int(core[(i + 2) % L]))
               for i in range(L)]
    triples.append((int(core[0]), int(core[1]), int(core[3])))
    hubs = [int(core[(j * (L // k)) % L]) for j in range(k)]
    pairs = [(int(node), hubs[j % k]) for j, node in enumerate(soft)]
    return triples, pairs


def clauses_3(t):
    out = []
    for a in itertools.product([0, 1], repeat=3):
        if (a[0] ^ a[1] ^ a[2]) == 0:
            continue
        out.append(tuple((v, 1 if x == 0 else -1) for v, x in zip(t, a)))
    return out


def clauses_2(p):
    a, b = p
    return [((a, 1), (b, -1)), ((a, -1), (b, 1))]


def gf2_rank(n, triples, pairs):
    basis = {}
    masks = [sum(1 << v for v in t) for t in triples] + [(1 << a) | (1 << b) for a, b in pairs]
    for m in masks:
        while m:
            t = m.bit_length() - 1
            if t in basis:
                m ^= basis[t]
            else:
                basis[t] = m
                break
    return len(basis)


def run(triples, pairs, seed):
    cl3 = [clauses_3(t) for t in triples]
    cl2 = [clauses_2(p) for p in pairs]
    allcl = cl3 + cl2
    owner = [(i, cl) for i, cls in enumerate(cl3) for cl in cls] + \
            [(len(cl3) + i, cl) for i, cls in enumerate(cl2) for cl in cls]
    cons_of_var = [[] for _ in range(N)]
    for ci, t in enumerate(triples):
        for v in t:
            if ci not in cons_of_var[v]:
                cons_of_var[v].append(ci)
    for i, (a, b) in enumerate(pairs):
        for v in (a, b):
            cons_of_var[v].append(len(cl3) + i)

    def pen(v, cons):
        tot = np.zeros(v.shape[0])
        for ci in cons:
            cls = cl3[ci] if ci < len(cl3) else cl2[ci - len(cl3)]
            for cl in cls:
                idxs = [i for i, _ in cl]
                sg = np.asarray([s for _, s in cl])[None, :]
                d = 1.0 - sg * v[:, idxs]
                tot = tot + 0.5 * d.min(axis=1)
        return tot

    def acc(v):
        ok = np.ones(v.shape[0], dtype=bool)
        for t in triples:
            ok &= ((v[:, t[0]] > 0).astype(int) + (v[:, t[1]] > 0)
                   + (v[:, t[2]] > 0)) % 2 == 0
        for a, b in pairs:
            ok &= (v[:, a] > 0) == (v[:, b] > 0)
        return ok

    rng = np.random.default_rng(seed + 90000)
    v = rng.uniform(-0.01, 0.01, (CHAINS, N))
    hit = np.full(CHAINS, -1, dtype=np.int64)
    for sweep in range(SWEEPS):
        for i in range(N):
            cons = cons_of_var[i]
            old = pen(v, cons)
            save = v[:, i].copy()
            flip = rng.random(CHAINS) < 0.5
            g = np.clip(save + 0.5 * rng.standard_normal(CHAINS), -1.0, 1.0)
            prop = np.where(flip, -save, g)
            v[:, i] = prop
            dE = pen(v, cons) - old
            okacc = rng.random(CHAINS) < np.exp(-np.clip(dE, 0.0, None) / T)
            v[:, i] = np.where(okacc, prop, save)
        good = acc(v)
        new = good & (hit < 0)
        hit[new] = sweep
        if (hit >= 0).all():
            break
    return hit


def main():
    out = {"n": N, "L": L, "soft": SOFT, "chains": CHAINS, "seeds": SEEDS,
           "T": T, "rows": []}
    print(f"n={N}, core L={L}, soft {SOFT}, {CHAINS} chains x {SEEDS} seeds, "
          f"arm S, T={T}")
    print(f"{'k':>4} {'rank':>5} {'solves':>8} {'trials':>7} {'p':>7} {'95% CI':>16}")
    res = {}
    for k in (1, 48):
        triples, pairs = build(k, seed=4242)
        r = gf2_rank(N, triples, pairs)
        tot = ok = 0
        for s in range(SEEDS):
            hit = run(triples, pairs, seed=s)
            ok += int((hit >= 0).sum())
            tot += CHAINS
        p = ok / tot
        lo = max(0.0, p - 1.96 * np.sqrt(p * (1 - p) / tot))
        hi = min(1.0, p + 1.96 * np.sqrt(p * (1 - p) / tot))
        print(f"{k:>4} {r:>5} {ok:>8} {tot:>7} {p:>7.3f} [{lo:.3f},{hi:.3f}]",
              flush=True)
        res[k] = (ok, tot)
        out["rows"].append({"k": k, "rank": r, "solves": ok, "trials": tot,
                            "p": p, "ci95": [lo, hi]})
    from math import comb

    def fisher(a, b, c, d):
        n = a + b + c + d
        r1 = a + b
        c1 = a + c

        def pr(x):
            return comb(c1, x) * comb(n - c1, r1 - x) / comb(n, r1)

        o = pr(a)
        lo = max(0, r1 - (n - c1))
        hi = min(r1, c1)
        return sum(pr(x) for x in range(lo, hi + 1) if pr(x) <= o * (1 + 1e-9))

    fp = fisher(res[1][0], res[1][1] - res[1][0],
                res[48][0], res[48][1] - res[48][0])
    print(f"\nFisher k=1 vs k=48: p = {fp:.4e}")
    out["fisher"] = fp
    tag = f"seeds{SEEDS}_sweeps{SWEEPS}"
    (HERE / f"E_3BODY_coupling_{tag}.json").write_text(json.dumps(out, indent=2))
    print(f"wrote E_3BODY_coupling_{tag}.json")


if __name__ == "__main__":
    # With no flags, run BOTH arms at a budget that completes in one invocation
    # (goal item 4a). The paper's figures used 20 seeds x 5000 sweeps, run as two
    # invocations because the first attempt timed out; pass --seeds 20 --sweeps 5000
    # to reproduce those exactly.
    SEEDS = DEFAULT_BOTH_SEEDS
    SWEEPS = DEFAULT_BOTH_SWEEPS
    import argparse
    ap = argparse.ArgumentParser(description="3-body coupling, k=1 versus k=48")
    ap.add_argument("--k", type=int, choices=[1, 48], default=None,
                    help="run a single arm; omit to run both")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--sweeps", type=int, default=None)
    a = ap.parse_args()
    if a.seeds is not None:
        SEEDS = a.seeds
    if a.sweeps is not None:
        SWEEPS = a.sweeps
    if a.k is not None:
        triples, pairs = build(a.k, seed=4242)
        r = gf2_rank(N, triples, pairs)
        ok = tot = 0
        for s in range(SEEDS):
            hit = run(triples, pairs, seed=s)
            ok += int((hit >= 0).sum())
            tot += CHAINS
        p = ok / tot
        lo = max(0.0, p - 1.96 * np.sqrt(p * (1 - p) / tot))
        hi = min(1.0, p + 1.96 * np.sqrt(p * (1 - p) / tot))
        print(f"k={a.k} rank={r} {ok}/{tot} p={p:.3f} [{lo:.3f},{hi:.3f}]")
    else:
        main()
