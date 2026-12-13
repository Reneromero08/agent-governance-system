"""Estimate links using only unlabeled probe columns and one target at a time.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks
"""
from itertools import combinations

import numpy as np

N = 22
PAIRS = tuple(combinations(range(N), 2))
UPPER = np.triu_indices(N, 1)


class Moments:
    def __init__(self):
        self.n = 0
        self.raw = np.zeros((N, N), dtype=np.int64)
        self.cross = np.zeros((4, N, N), dtype=np.int64)
        self.sums = np.zeros(4, dtype=np.int64)

    def add(self, counts):
        if counts.shape[1] != N+3 or counts.dtype != np.uint8 or counts.max() > 8:
            raise ValueError("Expected anonymous counts")
        self.n += len(counts)
        if self.n > 131072:
            raise ValueError("Panel exceeds integer bounds")
        x = counts[:, :N].astype(np.float64)
        y = np.column_stack([counts[:, N:], np.roll(counts[:, N], 1)]).astype(np.float64)
        # Every sum of integer products here is <= 2^17 * 8^3.
        self.raw += (x.T @ x).astype(np.int64)
        self.sums += y.sum(axis=0).astype(np.int64)
        for j in range(4):
            self.cross[j] += (x.T @ (x*y[:, j, None])).astype(np.int64)

    def pack(self):
        return dict(n=self.n, sums=self.sums.tolist(), raw=self.raw[UPPER].tolist(),
                    cross=[z[UPPER].tolist() for z in self.cross])


def scores(raw, n, count=None, cross=None):
    if len(raw) != len(PAIRS) or (count is None) != (cross is None):
        raise ValueError("Expected one task")
    vals = raw if cross is None else [n*c-count*v for c, v in zip(cross, raw, strict=True)]
    totals = [0]*N
    for (i, j), v in zip(PAIRS, vals):
        totals[i] += v
        totals[j] += v
    return [(N-2)*v-totals[i]-totals[j] for (i, j), v in zip(PAIRS, vals)]


def split(values):
    ranked = sorted(values)
    gaps = [b-a for a, b in zip(ranked, ranked[1:])]
    gap = max(gaps)
    if gaps.count(gap) != 1:
        return dict(edges=None, gap=gap)
    cut = ranked[gaps.index(gap)]
    return dict(edges=[i for i, v in enumerate(values) if v > cut], gap=gap)


def fit(left, right):
    a, b = split(left), split(right)
    return dict(halves=[a, b], edges=a["edges"] if a["edges"] == b["edges"] else None)


def adjacency(edges):
    graph = [set() for _ in range(N)]
    for i in edges:
        x, y = PAIRS[i]
        graph[x].add(y)
        graph[y].add(x)
    return graph


def components(edges):
    if edges is None:
        return None
    graph = adjacency(edges)
    if any(len(a) != 2 for a in graph):
        return None
    out, remaining = [], set(range(N))
    while remaining:
        x = min(remaining)
        path = [x]
        nxt = min(graph[x])
        while nxt != x:
            path.append(nxt)
            nxt = next(iter(graph[nxt]-{path[-2]}))
        remaining.difference_update(path)
        out.append(path)
    return out


def edge_ids(cycle, lag):
    ids = {tuple(sorted((v, cycle[(i+lag) % N]))) for i, v in enumerate(cycle)}
    return [i for i, p in enumerate(PAIRS) if p in ids]


def from_three(edges):
    paths = components(edges)
    if not paths or len(paths) != 1:
        return None
    # The step length is supplied here, after blind fitting.
    ordered = [paths[0][(i*pow(3, -1, N)) % N] for i in range(N)]
    return dict(order=ordered, targets=[edge_ids(ordered, d) for d in range(1, 12)])


def from_two(edges):
    paths = components(edges)
    if not paths or sorted(map(len, paths)) != [11, 11]:
        return None
    a, b = paths
    candidates = []
    for sign in (1, -1):
        for shift in range(11):
            order = [v for i in range(11) for v in (a[i], b[(shift+sign*i) % 11])]
            candidates.append(edge_ids(order, 1))
    return sorted(candidates)
