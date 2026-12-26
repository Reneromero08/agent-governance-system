"""Learn common relations among subsets without the order or an example translation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
from functools import cache
from itertools import combinations
from math import comb, sqrt

import numpy as np

WIDTH = 11
ORDERS = (1, 2, 3)


@cache
def subsets(k):
    return tuple(combinations(range(WIDTH), k))


@cache
def indices(k):
    return {s: j for j, s in enumerate(subsets(k))}


@cache
def subset_masks(k):
    return np.array([sum(1 << x for x in s) for s in subsets(k)])


@cache
def project(k):
    # Remove all functions lifted from subsets of order k-1.
    a, b = subset_masks(k-1)[:, None], subset_masks(k)
    lower = ((a & b) == a).astype(float)
    return np.eye(len(b))-lower.T @ np.linalg.solve(lower @ lower.T, lower)


@cache
def incidence(k):
    masks = subset_masks(k)
    return ((np.arange(1 << WIDTH)[:, None] & masks) == masks).astype(np.float32)


class Moments:
    """Only low-order cross products and the paired weight histogram survive."""
    def __init__(self):
        self.count = np.zeros((WIDTH+1, WIDTH+1), dtype=np.int64)
        self.cross = {k: np.zeros((len(subsets(k)),)*2, dtype=np.int64) for k in ORDERS}

    def add(self, bits):
        if (bits.ndim != 3 or bits.shape[1:] != (2, WIDTH) or len(bits) > 4096
                or bits.dtype != np.uint8 or np.any(bits > 1)):
            raise ValueError("Expected paired binary masks in small chunks")
        a, b = bits.sum(axis=2, dtype=np.int64).T
        np.add.at(self.count, (a, b), 1)
        x, y = (bits @ (1 << np.arange(WIDTH))).T
        for k in ORDERS:
            m = incidence(k)
            # Counts in this chunk are <=4096, exact in binary32.
            self.cross[k] += (m[x].T @ m[y]).astype(np.int64)


def variance(hist, k):
    # For uniform positions conditional on weight m, the variance of a
    # unit vector orthogonal to lower incidences is the probability of k
    # specific ones and k other specific zeros.
    numer = sum(int(n)*comb(m, k)*comb(WIDTH-m, k) for m, n in enumerate(hist))
    return numer/(int(sum(hist))*comb(WIDTH, k)*comb(WIDTH-k, k))


def polar(matrix, cutoff):
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.count_nonzero(s > cutoff))
    left, right = u[:, :rank], vt.T[:, :rank]
    def unit(z):
        return z/np.maximum(1e-14, np.linalg.norm(z, axis=1, keepdims=True))
    aligned = unit(left) @ unit(right).T > 0.5
    return rank, aligned, left @ right.T, float(s[0])


def consistent(k, allowed, answer_limit=4096, node_limit=200000):
    # Extend a partial injection only while every completed subset
    # still lands on an allowed subset in the second alphabet.
    ids = indices(k)
    finish = [[(i, s[:-1]) for i, s in enumerate(subsets(k)) if s[-1] == j]
              for j in range(WIDTH)]
    out = []
    nodes = 0

    def extend(prefix, remaining):
        nonlocal nodes
        nodes += 1
        if nodes > node_limit:
            return False
        if not remaining:
            out.append(list(prefix))
            return len(out) <= answer_limit
        for x in remaining:
            good = True
            for i, tail in finish[len(prefix)]:
                t = tuple(sorted([prefix[j] for j in tail]+[x]))
                if not allowed[i, ids[t]]:
                    good = False
                    break
            if good and not extend(prefix+(x,), tuple(v for v in remaining if v != x)):
                return False
        return True

    ok = extend((), tuple(range(WIDTH)))
    if not ok:
        return [], "limit"
    return (out, None) if out else ([], "empty")


def transport(f, k):
    ids = indices(k)
    return [ids[tuple(sorted(f[j] for j in s))] for s in subsets(k)]


def refine(family, k, matrix, cutoff):
    rank, allowed, unit, top = polar(matrix, cutoff)
    info = dict(rank=rank, leading=round(top, 8), cutoff=round(cutoff, 8), refusal=None)
    if not rank or family == "independent":
        return family, info
    if family == "all":
        candidate, info["refusal"] = consistent(k, allowed)
    else:
        source = np.arange(len(subsets(k)))
        candidate = [f for f in family if unit[source, transport(f, k)].sum() >= 0.82*rank]
        if not candidate:
            info["refusal"] = "empty"
    return candidate or family, info


def infer(data):
    h = data.count
    n = int(h.sum())
    if not n:
        raise ValueError("Empty observations")
    left, right = h.sum(axis=1), h.sum(axis=0)
    tv = int(abs(h*n-np.outer(left, right)).sum())/(2*n*n)
    family = "all" if tv > 9/sqrt(n) else "independent"
    states = [family]
    stats = []
    for k in ORDERS:
        p = project(k)
        scale = n*sqrt(variance(left, k)*variance(right, k))
        matrix = p @ data.cross[k] @ p / scale if scale else np.zeros_like(p)
        family, record = refine(family, k, matrix, 4*sqrt(len(p)/n))
        states.append(family)
        stats.append(record)
    return dict(n=n, dependence=round(tv, 9), spectra=stats, states=states)
