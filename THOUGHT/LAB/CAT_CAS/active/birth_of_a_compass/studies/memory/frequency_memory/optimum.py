"""Optimize the complete edge-history policy by exact backward induction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from hashlib import sha256
from math import comb
import numpy as np

from history import HORIZON, check, prepare, rows
from histograms import Layer, likelihood, live, splits

BITS = np.left_shift(1, np.arange(12)).astype(np.uint16)


def offers(horizon, prepared):
    # Before draw t+1, opened[i,k] counts successful suffixes after
    # a reveal of local vertex k in row i. Each true world has twelve
    # equiprobable raw events. Add once per matching endpoint.
    edge, succ, opened, _ = prepared
    row = np.arange(len(edge))[:, None]
    slot = np.arange(12)//3
    for t in reversed(range(horizon)):
        bound = 70*2**t*12**(horizon-t)
        if bound > np.iinfo(np.int64).max:
            opened = opened.astype(object)
        gain = np.zeros(edge.shape, dtype=opened.dtype)
        np.add.at(gain, (row, edge), opened[succ, slot])
        yield t, gain
        if t:
            # 12**(horizon-t) <= bound. The next layer will upcast
            # before combining endpoint or prior weights if needed.
            opened = np.stack([opened[succ, k].sum(axis=1) for k in range(4)], axis=1)


def solve(horizon=HORIZON, prepared=None):
    if prepared is None:
        prepared = prepare()
    check(1 <= horizon <= HORIZON, "Unsupported deadline")
    future, flags, tables, early, sizes, hashes = {}, {}, {}, {}, [], []
    for t, gain in offers(horizon, prepared):
        layer = Layer(t)
        now, rule, table = {}, {}, {}
        digest = sha256()
        for m in live(t):
            table[m] = gain[rows(m)]
            buy = likelihood(t, m) @ table[m]
            if t+1 == horizon:
                rule[m] = np.full(len(buy), 4095, dtype=np.uint16)
            else:
                keep = np.empty_like(buy)
                for e in range(12):
                    s, ids = layer.next(m, e)
                    keep[:, e] = future[s][ids]
                rule[m] = (buy >= keep) @ BITS
                np.maximum(buy, keep, out=buy)
            now[m] = buy.sum(axis=1)
            digest.update(rule[m].astype("<u2").tobytes())
        if t <= 10:
            early[t] = now
        future, flags[t], tables[t] = now, rule, table
        sizes.append(sum(map(len, rule.values())))
        hashes.append(digest.hexdigest())
        if horizon == HORIZON and t in (19, 18, 16, 12, 8, 4, 0):
            print("Backward", t, sizes[-1], flush=True)
    return dict(value=int(future[()][0]), flags=flags, tables=tables, early=early,
                representatives=sizes[::-1], total=comb(horizon+11, 12),
                digests=hashes[::-1], horizon=horizon, receipt=prepared[-1])


def locate(m, counts):
    from histograms import rank
    from history import canonical
    c, p = canonical(m)
    a = [counts[m.index(p.index(i))] for i in c]
    j = int(rank(np.array([a], dtype=np.int16), sum(a))[0])
    return c, p, j


def decision(result, history, e):
    m = tuple(sorted(set(history)))
    c, p, j = locate(m, [history.count(i) for i in m])
    return bool(int(result["flags"][len(history)][c][j]) >> p[e] & 1)
