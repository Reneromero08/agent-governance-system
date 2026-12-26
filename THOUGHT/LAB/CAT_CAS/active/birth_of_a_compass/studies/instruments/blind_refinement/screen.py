"""Filter missing combinations and actively try to observe them.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B challenge.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
from math import comb

import learner


def unlikely(n, a, b, pairs):
    """Exact comparison under a permutation of one column with fixed margins."""
    return 400*pairs*comb(n-a, b) <= comb(n, b)


def screen(model, rows):
    if model is None:
        return {}
    n = len(rows)
    full = (1 << n)-1
    columns = learner.group(rows)
    pairs = comb(model.kept.bit_count(), 2)
    kept = {}
    for i, j in model.related:
        for u, left in enumerate((full ^ columns[i], columns[i])):
            for v, right in enumerate((full ^ columns[j], columns[j])):
                if not left & right and unlikely(n, left.bit_count(), right.bit_count(), pairs):
                    kept[i, j] = (u, v)
    return kept


def challenge(edges, ask):
    """Nothing about the panel or the sampling population enters this rule."""
    needed = sorted({i for pair in edges for i in pair})
    seen = {i: ask(i) for i in needed}
    return {pair: missing for pair, missing in edges.items()
            if (seen[pair[0]], seen[pair[1]]) != missing}


def restrict(model, edges):
    if model is None:
        return None
    allowed = {i: 1 << i for i in learner.indices(model.kept)}
    for i, j in edges:
        allowed[i] |= 1 << j
        allowed[j] |= 1 << i
    effects = {i: tuple((fixed & allowed[i], ones & allowed[i]) for fixed, ones in replies)
               for i, replies in model.effects.items()}
    return model._replace(effects=effects, related=tuple(edges))
