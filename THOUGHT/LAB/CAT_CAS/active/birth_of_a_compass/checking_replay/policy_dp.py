"""Choose which four commands to buy and whether to finish checking an action.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
from fractions import Fraction
from functools import cache
from math import prod

from wiring import check
from search import NEG, POS, SAME, UNIVERSE, decision, plan, transition

# Likelihoods over perfect, ordinary weak, exceptional. Unit denominator 28.
# Exact menu and response orbits checked independently in command_space.py.
FIRST = {
    15: ((28, 6, 2), (0, 16, 0), (0, 6, 24), (0, 0, 0), (0, 0, 2)),
    23: ((28, 6, 0), (0, 16, 8), (0, 6, 12), (0, 0, 8), (0, 0, 0)),
}
UNSEEN = (28, 28, 28)
ROOT = (UNSEEN,)*3
UNIT = 5*28**3


def types():
    for x in range(8):
        normal = tuple(0 if x & (1 << i) else 1 for i in range(3))
        rare = x.bit_count() == 2
        yield x, normal, 4 if rare else 5
        if rare:
            yield x, tuple(2*k for k in normal), 1


TYPES = tuple(types())


@cache
def prior(seen):
    worlds = tuple(w for w, _ in UNIVERSE if w & seen == seen)
    weights = tuple(sum(w >> x & 1 for w in worlds) for x in range(8))
    labels = tuple(transition(seen, x) for x in range(8))
    check(worlds and decision(seen) is None and all(weights), "Expected an unresolved history")
    return len(worlds), weights, labels


@cache
def factors(state):
    return tuple((x, weight*prod(s[t] for s, t in zip(state, kind)))
                 for x, kind, weight in TYPES if all(s[t] for s, t in zip(state, kind)))


def replace(state, i, coeff):
    return state[:i]+(coeff,)+state[i+1:]


def options(state, immediate):
    pending = [i for i, s in enumerate(state) if s != UNSEEN and s[0] and sum(s[1:])]
    for i, s in enumerate(state):
        if immediate and pending and i not in pending:
            continue
        if s == UNSEEN:
            for menu, rows in FIRST.items():
                yield i, menu, {k: replace(state, i, row) for k, row in enumerate(rows) if any(row)}
        elif sum(bool(x) for x in s) > 1 and (not immediate or s[0]):
            # A complement gives the exact total over all eight paths.
            # Recover the first packet and hit count from its distinct mixed row.
            [(menu, hits)] = [(p, k) for p, rows in FIRST.items() for k, v in enumerate(rows) if v == s]
            yield i, 255-menu, {
                2*t-hits: replace(state, i, tuple(a if t == u else 0 for u, a in enumerate(s)))
                for t, a in enumerate(s) if a}


@cache
def solver(seen, immediate=False):
    count, weights, labels = prior(seen)

    @cache
    def solve(state):
        terms = factors(state)
        mass = sum(weights[x]*v for x, v in terms)
        if not mass:
            return 0, 0, None
        outcomes = {labels[x] for x, _ in terms}
        if len(outcomes) == 1:
            return mass, 0, outcomes.pop()
        choices = []
        for i, menu, responses in options(state, immediate):
            children = {k: solve(node) for k, node in responses.items()}
            check(mass == sum(c[0] for c in children.values()), "Mass conservation")
            valid = {k: node for k, node in responses.items() if children[k][0]}
            choices.append((mass+sum(c[1] for c in children.values()), i, menu, valid))
        cost, i, menu, valid = min(choices, key=lambda c: c[:3])
        return mass, cost, (i, menu, valid)

    check(solve(ROOT)[0] == 4*count*UNIT, "Different root weight")
    return solve


def baseline_cost(seen, tree):
    _, weights, _ = prior(seen)
    total = 0
    for x, kind, rep in TYPES:
        node = tree
        while isinstance(node, tuple):
            i, low, high = node
            # One packet, plus a second if the first is clean.
            total += weights[x]*rep*(28+FIRST[15][0][kind[i]])*28**2
            node = low if kind[i] else high
    return total


def exact():
    rows = {}
    for seen in range(256):
        if seen.bit_count() > 3 or decision(seen) is not None:
            continue
        n, weights, labels = prior(seen)
        costs = dict(early=baseline_cost(seen, plan(seen)[1]),
                     immediate=solver(seen, True)(ROOT)[1], flexible=solver(seen, False)(ROOT)[1])
        check(costs["flexible"] <= costs["immediate"] <= costs["early"], "Non-nested costs")
        rows[seen] = dict(n=n, weights=weights, labels=labels, costs=costs)

    @cache
    def expected(seen, arm):
        row = rows[seen]
        value = Fraction(row["costs"][arm], UNIT)
        for x, y in enumerate(row["labels"]):
            if y < NEG:
                value += row["weights"][x]*expected(seen | (1 << x), arm)
        return value / (row["n"]*(4-seen.bit_count()))

    values = {arm: expected(0, arm) for arm in rows[0]["costs"]}
    return dict(transitions=rows, unit=UNIT,
                uncapped={k: [str(v), float(v)] for k, v in values.items()})
