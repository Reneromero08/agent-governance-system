"""Finite observations, exact task preservation and selection under a stated cost."""
from itertools import combinations
from math import gcd
from operator import index

import numpy as np

from .modular_rank import rank_mod


def conflict(labels, targets):
    """Return two row indices with equal memory but different required outputs.

    Both sequences must be aligned and their elements hashable. For generation,
    supply the entire probability vector, not just its most probable outcome.
    """
    first, witness = {}, None
    for i, (key, value) in enumerate(zip(labels, targets, strict=True)):
        j, other = first.setdefault(key, (i, value))
        if witness is None and other != value:
            witness = j, i
    return witness


def least_cost(features, targets, costs):
    """Exact minimum-cost fixed subset of a small menu of deterministic features.

    Rows are hypotheses. Ties prefer fewer features, then lexicographic order.
    Costs are nonnegative integers and add across selected columns. Returns
    (cost, columns), or None if even the entire menu is insufficient.
    """
    rows = tuple(map(tuple, features))
    goals = tuple(targets)
    prices = tuple(map(index, costs))
    if len(rows) != len(goals) or not rows or any(len(r) != len(prices) for r in rows):
        raise ValueError("Expected one target per row and one cost per column")
    if any(c < 0 for c in prices):
        raise ValueError("Negative feature cost")
    if conflict(rows, goals) is not None:
        return None
    best = None
    for k in range(len(prices)+1):
        for cols in combinations(range(len(prices)), k):
            candidate = sum(prices[j] for j in cols), k, cols
            if best is not None and candidate >= best:
                continue
            labels = (tuple(row[j] for j in cols) for row in rows)
            if conflict(labels, goals) is None:
                best = candidate
    return best[0], best[2]


def decision_overlap(live, buyers, tests):
    """Score a probe by conflicting pairs, then total matches across predicted answers.

    Each integer bit mask in tests describes which live hypotheses can
    produce one answer. Overlapping answer sets are allowed.
    """
    yes, no = live & buyers, live & ~buyers
    different = total = 0
    for mask in tests:
        b, w = (yes & mask).bit_count(), (no & mask).bit_count()
        different += b*w
        total += (b+w)**2
    return different, total


def choose_probe(options, live, buyers, groups, *, by_action=True):
    """Greedy choice among equal-price probes, with input order breaking ties."""
    def cost(u):
        score = decision_overlap(live, buyers, groups[u])
        return score if by_action else (score[1],)
    return min(options, key=cost)


def mixture_kernel(observations):
    """Integer directions between indistinguishable probability mixtures.

    Columns are hypotheses. Rows are integer-valued expected statistics.
    Include normalization so splitting any returned row into positive and
    negative parts and rescaling yields two different mixtures of equal law
    for the supplied statistics. An empty basis means unique recovery.
    """
    a = np.asarray(observations, dtype=object)
    if a.ndim != 2 or not a.shape[1]:
        raise ValueError("Expected a matrix with one column per hypothesis")
    a = np.fromiter(map(index, a.flat), object, a.size).reshape(a.shape)
    if not len(a) or not a[0, 0] or not np.all(a[0] == a[0, 0]):
        a = np.vstack((a, np.ones(a.shape[1], dtype=object)))
    n = a.shape[1]
    lower = rank_mod(a)
    if lower == n:
        return np.empty((0, n), dtype=object)

    from sympy import ZZ
    from sympy.polys.matrices import DomainMatrix

    directions = DomainMatrix.from_list(a.tolist(), ZZ).nullspace().to_list()
    basis = np.empty((len(directions), n), dtype=object)
    for i, row in enumerate(directions):
        divisor = gcd(*row)
        basis[i] = [int(v)//divisor for v in row]
    if (a @ basis.T).any():
        raise ArithmeticError("Invalid mixture witness")
    # Usually the modular lower bound matches the rational upper bound.
    # A bad prime can depress either modular rank. Fall back to rationals.
    if lower + len(basis) != n or rank_mod(basis) != len(basis):
        for matrix, expected in ((a, n-len(basis)), (basis, len(basis))):
            if len(matrix) and DomainMatrix.from_list(matrix.tolist(), ZZ).rank() != expected:
                raise ArithmeticError("Unverified kernel dimension")
    return basis
