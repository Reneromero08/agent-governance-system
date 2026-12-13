"""Integrate all words for each paid history using only local endpoint incidences.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from functools import cache
from itertools import combinations_with_replacement
from math import comb

import numpy as np

from order_source import check

PAIRS = tuple(combinations_with_replacement(range(23), 2))


@cache
def likelihood(setting, m, a, b, c):
    # Force a warm-hit, b warm-miss and c unseen positions high.
    k, lo, hi = setting
    if a > m or b > 11-m or c > 11:
        return 0
    z = 0
    for i in range(a, m+1):
        hit = comb(m-a, i-a)*hi**i*lo**(m-i)
        for j in range(b, 12-m):
            r = k-i-j-c
            if 0 <= r <= 11-c:
                miss = comb(11-m-b, j-b)*(67-hi)**j*(67-lo)**(11-m-j)
                z += hit*miss*comb(11-c, r)
    return z


@cache
def account(setting, graphs, m, a, b, c, v, link):
    # The graph-weighted sum of adjacent high pairs over the
    # same completions. Each edge can have zero, one or both
    # endpoints already in the forced set.
    base = likelihood(setting, m, a, b, c)
    total = 0
    deg = 2*graphs
    for size, given, from_b, inside, da, db in (
        (m, a, v, link*a, 1, 0),
        (11-m, b, deg*c-v, link*b, 0, 1)
    ):
        from_a = deg*given
        empty = deg*size-from_a-from_b+inside
        total += empty*likelihood(setting, m, a+da, b+db, c+1)
        total += (from_a-inside)*likelihood(setting, m, a, b, c+1)
        total += (from_b-inside)*likelihood(setting, m, a+da, b+db, c)
        total += inside*base
    return base, total


class Integrator:
    def __init__(self, setting, weights):
        self.setting = setting
        self.graphs = int(weights.sum())//22
        check(all(np.all(weights.sum(axis=axis) == 2*self.graphs) for axis in (0, 1)),
              "Regular bipartite model")
        self.weights = weights
        matrix = np.zeros((23, 23), dtype=np.int64)
        matrix[:22:2, 1:22:2] = weights
        self.link = (matrix+matrix.T).tolist()

    def tables(self, history):
        bit = [(history >> j) & 1 for j in range(11)]
        m = sum(bit)
        v = (np.array(bit) @ self.weights).tolist()
        features = []
        for r, s in zip(bit, v):
            features.extend([(r, 1-r, 0, 0), (0, 0, 1, s)])
        features.append((0, 0, 0, 0))
        n = np.empty((23, 23), dtype=object)
        adj = np.empty_like(n)
        for i, j in PAIRS:
            a, b, c, t = features[i]
            if i != j:
                r, s, u, z = features[j]
                a, b, c, t = a+r, b+s, c+u, t+z
            mass, edges = account(self.setting, self.graphs, m, a, b, c, t, self.link[i][j])
            n[i, j] = n[j, i] = mass
            adj[i, j] = adj[j, i] = edges
        k = self.setting[0]
        check(n[22, 22] > 0 and sum(n[:22, 22]) == k*n[22, 22], "Warm likelihood")
        check(sum(adj[:22, 22]) == k*adj[22, 22], "Warm adjacency")
        return n, adj

    def signed(self, n, adj, gross):
        k = self.setting[0]
        base = gross*(22+28*k)-67*(22+14*k)
        return n*(base*self.graphs)+adj*(196*gross)


def leaves(setting, z):
    _, lo, hi = setting
    delta = hi-lo
    full = z[22, 22]
    part = z[:22, 22]
    hit = lo*full+delta*part
    hh = lo**2*full+lo*delta*(part[:, None]+part)+delta**2*z[:22, :22]
    hm = 67*hit[:, None]-hh
    mh = 67*hit[None, :]-hh
    mm = 67**2*full-hh-hm-mh
    return hit, (mm, hm, mh, hh)


def legacy(plan, raw):
    d, a, b, mask = plan
    i = (20+d) % 22
    fixed = rerouted = 0
    for j, leaf in enumerate(raw):
        v = leaf[i, (i+(a, b)[j % 2]) % 22]
        fixed += v*((mask >> j) & 1)
        rerouted += max(v, 0)
    return fixed, rerouted


def search(setting, z, plan):
    hit, raw = leaves(setting, z)
    first = 67*(np.maximum(0, hit)+np.maximum(0, 67*z[22, 22]-hit))
    mm, hm, mh, hh = (np.maximum(0, t) for t in raw)
    miss, yes = mm+mh, hm+hh
    pair = (miss+yes).max()
    optimal = miss.max(axis=1)+yes.max(axis=1)
    best = optimal.max()
    passive = 67**2*max(0, z[22, 22])
    fixed, rerouted = legacy(plan, raw)
    check(best >= pair >= max(first) >= passive and best >= rerouted >= fixed, "Budget order")
    check(all(x >= passive for x in first), "Discard option")
    forced = max(optimal[1::2]) < best
    zero = max(first[optimal == best]) == passive
    scores = dict(initial=passive, single=max(first), frozen=fixed, reprice=rerouted,
                  planned=pair, feedback=best)
    events = dict(must_revisit=forced, must_zero=zero, both=zero and forced,
                  strict=best > pair, strict_revisit=best > pair and forced and zero)
    return scores, events, max(optimal[::2]), max(optimal[1::2])
