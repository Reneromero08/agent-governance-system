"""Induce a limit on combinations of two signed residuals from veto bits.

FRAME: readout
OFF-FRAME: sign measurements with a bounded analog input
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_vernier.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize a recursive experiment generator from rejected controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact normalized signals in software, no hardware claim
"""
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, product
from math import gcd

import numpy as np


def rays(k):
    return sorted(((a, b) for a, b in product(range(k+1), repeat=2) if gcd(a, b) == 1),
                  key=lambda t: Fraction(t[0], sum(t)))


def row(state, m, n):
    a, b, c, d = state
    return m*b+n*d, m*a+n*c


def veto(state, g, command):
    u, v = command
    return any(abs(u*x-v*y) > g*(x+y) for x, y in (state[:2], state[2:]))


def calibration(short):
    examples = []
    for g in (1, 2):
        for left, right in combinations(rays(3), 2):
            state = left+right
            if short and state not in ((0, 1, 1, 0), (0, 1, 1, 1), (1, 1, 1, 0)):
                continue
            if veto(state, g, row(state, 1, 1)):
                continue
            for m in range(1, 15):
                ok = int(not veto(state, g, row(state, m, 1)))
                examples.append(state+(g, m, ok))
    return examples


def columns(state):
    linear = [1, *state]
    return linear+[x*y for x, y in combinations_with_replacement(state, 2)]


def hypotheses():
    # Sparse integer inequalities on ordinary monomials.
    for size in range(1, 5):
        for support in combinations(range(20), size):
            for signs in product((-1, 1), repeat=size):
                w = [0]*20
                for i, sign in zip(support, signs, strict=True):
                    w[i] = sign
                yield w


def features(example):
    a, b, c, d, g, m, _ = example
    terms = columns((a, b, c, d))
    return [g*z for z in terms[:5]]+[-m*z for z in terms]


def induce(short):
    examples = calibration(short)
    x = np.array(list(map(features, examples)), dtype=np.int64)
    labels = np.array([e[-1] for e in examples])
    library = np.array(list(hypotheses()), dtype=np.int64)
    candidates = library
    errors = []
    while len(candidates):
        miss = np.flatnonzero(((x @ candidates[0]) >= 0) != labels)
        if not len(miss):
            break
        i = int(miss[0])
        candidates = candidates[((candidates @ x[i]) >= 0) == labels[i]]
        errors.append(dict(example=examples[i], survivors=len(candidates)))
    rebuilt = library
    for step in errors:
        sample = step['example']
        rebuilt = rebuilt[((rebuilt @ np.array(features(sample))) >= 0) == sample[-1]]
    assert np.array_equal(rebuilt, candidates)
    return dict(rows=len(examples), approved=sum(e[-1] for e in examples), errors=errors,
                hypotheses=len(library), survivors=len(candidates),
                rule=candidates[0].tolist() if len(candidates) else None)


def caps(rule, state, g):
    if rule is None:
        return None
    result = []
    for endpoints in (state, state[::-1]):
        t = columns(endpoints)
        numerator = g*sum(x*y for x, y in zip(rule[:5], t[:5], strict=True))
        denominator = sum(x*y for x, y in zip(rule[5:], t, strict=True))
        if denominator <= 0:
            return None
        result.append(max(0, numerator//denominator))
    return tuple(result)


def issue(rule, state, g):
    bounds = caps(rule, state, g)
    if bounds is None:
        return []
    h, k = bounds
    return sorted(row(state, i, j) for i in range(1, h+1)
                  for j in range(1, k+1) if gcd(i, j) == 1)


def restore(history):
    # Read only the commands and signs. No retained geometric state.
    lo, hi = (0, 1), (1, 0)
    for event in history:
        for (u, v), sign in zip(event['commands'], event['signs'], strict=True):
            if sign > 0 and v*lo[1] > u*lo[0]:
                lo = v, u
            if sign < 0 and v*hi[1] < u*hi[0]:
                hi = v, u
    return lo+hi
