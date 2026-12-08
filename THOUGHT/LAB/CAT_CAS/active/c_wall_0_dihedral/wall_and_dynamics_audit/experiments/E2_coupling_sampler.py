"""E2: 2-body coupling under the SAMPLER, matching the 3-body protocol.

FRAME: calibration

Pre-registered conceptually in GOAL_V3.md D2; the decision rule is the same as the
3-body coupling test so that the two arities are compared like with like.

The earlier 2-body coupling result (experiment B) used the gradient flow. The 3-body
result used a sampler, because mixed-arity input cannot be passed to the flow harness.
This runs the 2-body family under the sampler, removing the cross-arity dynamics
confound.

Instance: n=128, core L=80 (2-body cycle), 48 soft nodes attached by 2-body edges to k
distinct core nodes. 128 edges, rank 127, exactly 2 solutions at both k.
Sampler: single-site Metropolis, sign-flip proposals (the arm that works), T=0.2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N, L = 128, 80
SOFT = N - L
CHAINS, SEEDS, SWEEPS, T = 50, 20, 5000, 0.2


def build(k, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(N)
    core, soft = order[:L], order[L:]
    pairs = [(int(core[i]), int(core[(i + 1) % L])) for i in range(L)]
    hubs = [int(core[(j * (L // k)) % L]) for j in range(k)]
    pairs += [(int(node), hubs[j % k]) for j, node in enumerate(soft)]
    return pairs


def clauses_2(p):
    a, b = p
    return [((a, 1), (b, -1)), ((a, -1), (b, 1))]


def gf2_rank(n, pairs):
    basis = {}
    for a, b in pairs:
        m = (1 << a) | (1 << b)
        while m:
            t = m.bit_length() - 1
            if t in basis:
                m ^= basis[t]
            else:
                basis[t] = m
                break
    return len(basis)


def run(pairs, seed):
    cls = [clauses_2(p) for p in pairs]
    cons_of_var = [[] for _ in range(N)]
    for i, (a, b) in enumerate(pairs):
        cons_of_var[a].append(i)
        cons_of_var[b].append(i)

    def pen(v, cons):
        tot = np.zeros(v.shape[0])
        for ci in cons:
            for cl in cls[ci]:
                idxs = [i for i, _ in cl]
                sg = np.asarray([s for _, s in cl])[None, :]
                d = 1.0 - sg * v[:, idxs]
                tot = tot + 0.5 * d.min(axis=1)
        return tot

    def acc(v):
        ok = np.ones(v.shape[0], dtype=bool)
        for a, b in pairs:
            ok &= (v[:, a] > 0) == (v[:, b] > 0)
        return ok

    rng = np.random.default_rng(seed + 70000)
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
    print(f"n={N}, core L={L}, soft {SOFT}, {CHAINS} chains x {SEEDS} seeds, "
          f"arm S, T={T}")
    print(f"{'k':>4} {'rank':>5} {'solves':>8} {'trials':>7} {'p':>7} {'95% CI':>16}")
    out = {"n": N, "L": L, "chains": CHAINS, "seeds": SEEDS, "T": T, "rows": []}
    res = {}
    for k in (1, 48):
        pairs = build(k, seed=4242)
        r = gf2_rank(N, pairs)
        ok = tot = 0
        for s in range(SEEDS):
            hit = run(pairs, s)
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
        A = max(0, r1 - (n - c1))
        B = min(r1, c1)
        return sum(pr(x) for x in range(A, B + 1) if pr(x) <= o * (1 + 1e-9))

    fp = fisher(res[1][0], res[1][1] - res[1][0],
                res[48][0], res[48][1] - res[48][0])
    print(f"\nFisher k=1 vs k=48 under the sampler: p = {fp:.4e}")
    out["fisher"] = fp
    (HERE / "E2_coupling_sampler.json").write_text(json.dumps(out, indent=2))
    print("wrote E2_coupling_sampler.json")


if __name__ == "__main__":
    main()
