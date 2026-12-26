"""Trace impossible fits to odd parity sets and compose new products from bit tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B grow.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 growing a coordinate language from witnessed contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from functools import lru_cache
from math import comb

import numpy as np


DIM = 6
AXES = tuple(1 << i for i in range(DIM))
POINTS = tuple(range(1 << DIM))
BASE = tuple(m for m in POINTS if m.bit_count() <= 2)
REPEATS, CUT, VALIDATE = 256, 144, 128


def order(mask):
    return mask.bit_count(), mask


def product(mask, z):
    return int(z & mask == mask)


def readings(poly):
    return sum((sum(product(m, z) for m in poly) % 2) << z for z in POINTS)


def degree(poly):
    return max((m.bit_count() for m in poly), default=0)


def column(axis):
    return sum(1 << z for z in POINTS if axis & z)


BITS = tuple((axis, column(axis)) for axis in AXES)


def separate(witness):
    """Return the shortest conjunction odd on these points. No requested depth."""
    if not witness:
        raise ValueError("Empty contradiction")

    @lru_cache(None)
    def descend(points):
        if points.bit_count() % 2:
            return 0
        # Constant cuts cannot help. Each remaining cut strictly reduces the set.
        return min((axis | descend(points & split) for axis, split in BITS
                    if 0 < points & split < points), key=order)

    found = descend(witness)
    return found, descend.cache_info().misses


def solve(samples, features):
    """Each row carries the subset of observations used to obtain it."""
    ordered = sorted(features, key=order)
    basis = {}
    for z, y in samples:
        row = sum(1 << i for i, term in enumerate(ordered) if z & term == term)
        trace = 1 << z
        while row:
            pivot = row & -row
            if pivot not in basis:
                basis[pivot] = row, y, trace
                break
            prev, label, points = basis[pivot]
            row ^= prev
            y ^= label
            trace ^= points
        if not row and y:
            return None, trace
    coeff = 0
    for pivot in sorted(basis, reverse=True):
        row, y, _ = basis[pivot]
        if ((row & coeff).bit_count() % 2) ^ y:
            coeff |= pivot
    return [m for i, m in enumerate(ordered) if (coeff >> i) & 1], 0


def grow(samples, inherited=()):
    added = []
    language = set(BASE).union(inherited)
    while True:
        poly, witness = solve(samples, language)
        if not witness:
            return dict(poly=poly, order=degree(poly), added=added, size=len(language))
        new, work = separate(witness)
        if new in language:
            raise ArithmeticError("Witness not orthogonal to current language")
        language.add(new)
        added.append([hex(witness), new, work])


def region(labels):
    """Extend the most faulty four-face across the half-cube boundary."""
    if len(labels) != 32:
        raise ValueError("Need the first half")
    faces = [tuple(x for x in range(32) if bool(x & bit) == value)
             for bit in AXES[:-1] for value in (False, True)]
    choice = max(faces, key=lambda face: sum(labels[x] for x in face))
    return tuple(x+32 for x in choice)


def residual_votes(old, chart, indices, ends, repeats):
    if ends.shape != (len(indices), repeats) or ends.dtype != np.uint8:
        raise ValueError("Comparison dimensions")
    if set(np.unique(ends)).intersection(chart):
        raise ValueError("Non-familiar successor")
    table = np.fromiter((old >> x & 1 for x in range(256)), dtype=np.uint8)
    return (table[ends] ^ table[[chart[z] for z in indices], None]).sum(axis=1).tolist()


def patch(old, chart, poly):
    rule = readings(poly)
    return old ^ sum(1 << chart[z] for z in POINTS if rule >> z & 1)


def possible(order_bound):
    # The unobserved set is one codimension-two face. Differences are
    # divisible by its two-literal indicator.
    return 1 << sum(comb(DIM-2, i) for i in range(order_bound-1))


def begin(old, chart, buy):
    """The shared first 48 requests. Only the fresh observations select a face."""
    samples, log = [], dict(queries=[])

    def acquire(indices):
        votes = residual_votes(old, chart, indices, buy(indices), REPEATS)
        log["queries"].extend(zip(indices, votes, strict=True))
        if any(max(x, REPEATS-x) < CUT for x in votes):
            return False
        samples.extend((z, int(2*x > REPEATS)) for z, x in zip(indices, votes, strict=True))
        return True

    if not acquire(tuple(range(32))):
        return log, None, None, None
    expansion = region([y for _, y in samples])
    if not acquire(expansion):
        return log, None, None, None
    rest = sorted(set(range(32, 64)).difference(expansion), key=lambda z: (old >> chart[z] & 1, z))
    return log, samples, rest, acquire


def observe(old, chart, buy):
    """Unrestricted discovery. This routine has no sign balance or truth input."""
    log, samples, remaining, acquire = begin(old, chart, buy)
    if samples is None:
        return log
    early = log["early"] = grow(samples)
    early["completions"] = possible(early["order"])
    if not acquire(tuple(remaining)):
        return log
    full = log["full"] = grow(samples, [entry[1] for entry in early["added"]])
    # Baselines get the exact same observations.
    fixed, _ = solve(samples, BASE)
    widest, _ = solve(samples, POINTS)
    if widest != full["poly"]:
        raise ArithmeticError("Two fits disagree on a complete cube")
    log.update(fixed=fixed, widest=widest)
    return log


def balanced(old, chart, buy):
    """Separate policy. Only this buyer uses the known total of 32 true ones."""
    log, samples, rest, acquire = begin(old, chart, buy)
    if samples is None:
        return log
    ones = 32-sum(y ^ (old >> chart[z] & 1) for z, y in samples)
    if not 0 <= ones <= len(rest):
        return log
    log["completions"] = comb(len(rest), ones)
    while 0 < ones < len(rest):
        z = rest.pop(0)
        if not acquire((z,)):
            return log
        ones -= samples[-1][1] ^ (old >> chart[z] & 1)
    for z in rest:
        samples.append((z, int(ones > 0) ^ (old >> chart[z] & 1)))
    # All labels now determined. Coefficients are subset parities.
    log["inferred"] = rest
    log["poly"] = sorted((m for m in POINTS if
                          sum(y for z, y in samples if z & m == z) % 2), key=order)
    return log
