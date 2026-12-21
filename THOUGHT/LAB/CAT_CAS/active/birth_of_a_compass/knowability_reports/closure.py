"""Generate a population contrast, then try compositions until one splits it.

FRAME: readout
OFF-FRAME: matching anonymous populations on a finite dispatcher
CARRIER: catalytic_tape
REPRO: python3 -B audit_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing self-generated distinctions across anonymous protocols
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from math import lcm
from random import Random

from protocol_induction import deploy

STATES = range(16)
LOCAL = [(i,) for i in range(4)]
FULL = (0, 1, 2, 3)
PAIRS = list(combinations(STATES, 2))


def bind(parent, read):
    if parent is None:
        result = {}
        for i in FULL:
            for j in range(8):
                if read(i, j) > 1:
                    result[i] = (1, j)
                    break
            else:
                return None
        return result
    return deploy(parent, read, lambda w: {i: (s, j) for s, i, j in w})


def null(classes):
    basis = {}
    for labels in classes:
        for value in sorted(set(labels)):
            row = [Fraction(int(x == value)) for x in labels]
            for i in STATES:
                if not row[i]:
                    continue
                if i not in basis:
                    basis[i] = [x / row[i] for x in row]
                    break
                row = [x - row[i]*y for x, y in zip(row, basis[i])]
    if len(basis) == 16:
        return None
    v = [Fraction(0)]*16
    v[next(i for i in STATES if i not in basis)] = Fraction(1)
    for i in sorted(basis, reverse=True):
        v[i] = -sum(x*y for x, y in zip(v, basis[i]))
    scale = lcm(*(x.denominator for x in v))
    return [int(x*scale) for x in v]


def populations(v):
    return tuple({x: s*n for x, n in enumerate(v) if s*n > 0} for s in (1, -1))


def calibrate(ask, word):
    labels = list(STATES)
    for x, y in PAIRS:
        if ask(word, ({x: 1}, {y: 1})) is None:
            labels[y] = labels[x]
    return labels


def fit(queries, rules, mode):
    menu = [w for n in range(1, 5) for w in combinations_with_replacement(FULL, n)]
    Random(rules['order']).shuffle(menu)
    installed = ([] if mode == 'cold' else [FULL]) + LOCAL
    added, events = [], []
    cache = [{} for _ in queries]
    while True:
        for j, ask in enumerate(queries):
            for w in installed:
                if w not in cache[j]:
                    labels = calibrate(ask, w)
                    if w == FULL and mode == 'shuffle':
                        Random(rules['shuffle']+j).shuffle(labels)
                    cache[j][w] = labels
            v = null(cache[j].values())
            if v:
                break
        else:
            return added, events, True
        if len(added) >= 65:
            return added, events, False
        event = dict(source=j, contrast=v, attempts=[])
        events.append(event)
        for w in menu:
            if w in installed:
                continue
            answer = queries[j](w, populations(v))
            event['attempts'].append([list(w), answer])
            if answer is not None:
                added.append(list(w))
                installed.append(w)
                break
        else:
            return added, events, False
