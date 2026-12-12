"""Infer a minimal product correction from paid successor observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B repair.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 diagnosing and repairing a failed coordinate from fresh comparisons
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from dataclasses import dataclass
from functools import reduce
from operator import xor

import numpy as np


DIM = 6
POINTS = tuple(range(1 << DIM))
BASIS = tuple(1 << i for i in range(DIM))
ANCHORS = (0, *BASIS)
PAIRS = tuple(z for z in POINTS if z.bit_count() == 2)
RESERVE = tuple(z for z in POINTS if z.bit_count() > 2)
POLICIES = ("stop", "affine", "wide", "pilot", "selective")
REQUESTS = {"anchors": (ANCHORS, 512), "pilot": (PAIRS, 64), "confirm": (PAIRS, 512)}
CHECK = 128
CUT = 318


def chart(support):
    missing = [x for x in range(256) if not support >> x & 1]
    if len(missing) != len(POINTS):
        return None
    words = [missing[0]]
    for x in missing[1:]:
        if x not in words:
            shift = x ^ words[0]
            words += [v ^ shift for v in words]
            if len(words) > len(missing):
                return None
    return tuple(words) if sorted(words) == missing else None


def dot(u, z):
    return (u & z).bit_count() % 2


@dataclass(frozen=True)
class Rule:
    constant: int
    linear: int
    products: tuple

    def at(self, z):
        return reduce(xor, (dot(u, z) & dot(v, z) for u, v in self.products),
                      self.constant ^ dot(self.linear, z))

    def patch(self, old, words):
        return old ^ sum(self.at(z) << words[z] for z in POINTS)


def interpolate(values):
    origin = values[0]
    slopes = sum(b for b, v in zip(BASIS, values[1:], strict=True) if v != origin)
    return Rule(origin, slopes, ())


def factor(affine, odd):
    """Remove a rank-two alternating form at each pivot. Fold squares into slopes."""
    matrix = [sum(z ^ b for z in odd if z & b) for b in BASIS]
    slopes, factors = affine.linear, []
    while any(matrix):
        i = next(k for k, row in enumerate(matrix) if row)
        j = (matrix[i] & -matrix[i]).bit_length()-1
        u, v = matrix[j], matrix[i]
        factors.append((u, v))
        slopes ^= u & v
        matrix = [row ^ (v if b & u else 0) ^ (u if b & v else 0)
                  for b, row in zip(BASIS, matrix, strict=True)]
        if matrix[i] or matrix[j] or len(factors) > DIM//2:
            raise ArithmeticError("Alternating elimination failed")
    return Rule(affine.constant, slopes, tuple(factors))


def contradictions(affine, votes, size):
    return tuple(z for z, n in zip(PAIRS, votes, strict=True)
                 if 2*n != size and (2*n > size) != affine.at(z))


def decisive(votes):
    return all(max(n, 512-n) >= CUT for n in votes)


def mismatch(old, words, positions, sample, n, support):
    if sample.shape != (len(positions), n) or sample.dtype != np.uint8:
        raise ValueError("Invalid comparison panel")
    if any(not support >> int(x) & 1 for x in np.unique(sample)):
        raise ValueError("Comparison ends outside familiar set")
    bits = np.fromiter((old >> x & 1 for x in range(256)), dtype=np.uint8)
    return (bits[sample] ^ bits[[words[z] for z in positions], None]).sum(axis=1).tolist()


def propose(policy, support, old, buy):
    """All sensor data enter via buy. Never consume the validation panel here."""
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    words = chart(support)
    votes = {}
    log = dict(votes=votes, paid=0, witness=[], odd=[])

    def ask(stage):
        where, n = REQUESTS[stage]
        sample = buy(tuple(words[z] for z in where), n)
        log["paid"] += sample.size
        votes[stage] = mismatch(old, words, where, sample, n, support)
        return votes[stage]

    def done(rule):
        if rule is None:
            return None, log
        table = rule.patch(old, words)
        log.update(constant=rule.constant, linear=rule.linear, products=list(rule.products),
                   table=hex(table))
        return table, log

    if words is None:
        return done(None)
    if policy == "stop":
        return done(Rule(0, 0, ()))
    votes0 = ask("anchors")
    if not decisive(votes0):
        return done(None)
    candidate = interpolate([int(n > 256) for n in votes0])
    if policy == "affine":
        return done(candidate)
    if policy != "wide":
        witness = contradictions(candidate, ask("pilot"), 64)
        log["witness"] = list(witness)
        if policy == "pilot" or not witness:
            log["odd"] = list(witness)
            return done(factor(candidate, witness))
    full = ask("confirm")
    if not decisive(full):
        return done(None)
    odd = contradictions(candidate, full, 512)
    log["odd"] = list(odd)
    return done(factor(candidate, odd))


def validate(table, support, sample):
    misses = mismatch(table, chart(support), RESERVE, sample, CHECK, support)
    hits = [CHECK-n for n in misses]
    return dict(hits=hits, passed=min(hits) >= 72 and 3*sum(hits) >= 2*len(hits)*CHECK)
