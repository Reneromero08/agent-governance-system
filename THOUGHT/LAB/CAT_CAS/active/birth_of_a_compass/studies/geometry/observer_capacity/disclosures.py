"""Recompute supports and price one-part disclosures on a 64-family tree.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B packing.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting
"""
from functools import cache
from itertools import product
from random import Random

from capacity import check
from screen import inspect
from shells import anonymous, letters, shells, tree
from validation import lower

PARTS = ((1, 4), (2, 5), (3, 6))
SIZES = tuple(map(len, shells(PARTS)))
FULL = tuple(range(len(PARTS)))
PIVOT = -1
UNKNOWN = -2


@cache
def relation(residual):
    """Unknown peers use the remaining quotas, including selection without replacement."""
    spare = tuple(k for k, count in enumerate(residual) if count)

    def choices(a):
        return spare if a == UNKNOWN else (a,)

    def levels(a):
        return (0,) if a == PIVOT else PARTS[a]

    def cell(i, j):
        ans = 0
        for a in choices(i):
            for b in choices(j):
                if i == j == UNKNOWN and a == b and residual[a] < 2:
                    continue
                ans |= letters(levels(a), levels(b))
        return ans
    return {i: {j: cell(i, j) for j in (PIVOT, UNKNOWN)+FULL} for i in (PIVOT, UNKNOWN)+FULL}


def partial(counts):
    remain = tuple(size-x for size, x in zip(SIZES, counts, strict=True))
    # Only zero, one and more than one matter to two-point projections.
    pairs = relation(tuple(min(2, x) for x in remain))
    kinds = [PIVOT]+[k if i < counts[k] else UNKNOWN
                     for k, total in enumerate(SIZES) for i in range(total)]
    return [[3 if i == p else pairs[a][b] for i, b in enumerate(kinds)]
            for p, a in enumerate(kinds)]


def distinct_count(counts):
    seen = sum(x > 0 for x in counts)
    partial_group = any(0 < x < total for x, total in zip(counts, SIZES))
    return seen+int(not partial_group and counts != SIZES)


def game(loan, seed):
    check(partial(SIZES) == tree(PARTS), "Complete record changed")
    rng = Random(seed)
    seen = {}
    histogram = [0]*4
    for counts in product(*(range(x+1) for x in SIZES)):
        table, _ = anonymous(partial(counts), rng, loan)
        chosen = inspect(table)
        check(chosen and len(chosen)-1 == distinct_count(counts), ("Wrong packing", counts))
        a = len(chosen)-1
        seen[counts] = a
        histogram[a] += 1
    initial = (0,)*3
    worst = [min(a for state, a in seen.items() if sum(state) == k) for k in range(64)]
    frontiers = []
    for f in range(4):
        wanted = lower(64, 3, f)

        @cache
        def value(state):
            if lower(64, seen[state], f) <= wanted:
                return 0
            # All undisclosed names are exchangeable. Every part with
            # a nonzero quota can be the next answer.
            return 1 + max(value(state[:j]+(x+1,)+state[j+1:])
                           for j, x in enumerate(state) if x < SIZES[j])

        shortest = min(sum(s) for s, a in seen.items() if lower(64, a, f) <= wanted)
        bound = value(initial)
        check(bound == sum(sorted(SIZES, reverse=True)[:shortest-1]), "Worst path mismatch")
        check(bound == next(k for k, a in enumerate(worst) if lower(64, a, f) <= wanted),
              "Fixed horizon mismatch")
        frontiers.append(dict(f=f, price=wanted, retained=shortest, guarantee=bound,
                              bellman_states=value.cache_info().currsize))
        value.cache_clear()
    return dict(records=len(seen), by_packing=histogram, worst_by_depth=worst,
                prices=frontiers)
