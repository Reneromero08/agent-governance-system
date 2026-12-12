"""Controllers receive the public projection, purchased readings and local history.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 budget independent checks under hidden faults
BRANCH_STATUS: OPEN
OFF_MOONSHOT: ordered sums and simulated sensor costs
OFF-FRAME: resolves a value for calibration
"""
from collections import deque
from functools import lru_cache
from math import gcd
from random import Random
from typing import NamedTuple

NAMES = ("Screen", "Alarm", "Random", "Cheapest", "Compass", "Challenge", "Certify")
PREMIUM = 4


class View(NamedTuple):
    bank: int
    base: tuple        # clipped terms
    slots: tuple       # saturated primes by term
    initial: tuple     # (prime, owner, paid exponent) in plan order
    missing: tuple     # (prime, owner) with no exact answer yet
    cap: int = 2


def valuation(n, p):
    if n <= 0 or p < 2:
        raise ValueError("Invalid valuation")
    e = 0
    while n % p == 0:
        n //= p
        e += 1
    return e


def valid(row):
    a, b, c = row
    return 0 < a <= b and a+b == c and gcd(a, b) == 1


def compatible(n, clipped, slots):
    """Only primes that reached the cap may explain the leftover ratio."""
    if n <= 0 or n % clipped:
        return False
    n //= clipped
    for p in slots:
        while n % p == 0:
            n //= p
    return n == 1


def partial(view):
    t = list(view.base)
    for p, i, e in view.initial:
        t[i] *= p**(e-view.cap)
    return t


@lru_cache(65536)
def screen(view):
    t = partial(view)
    if view.missing:
        i = view.missing[0][1]  # the selective plan leaves only this term
        a, b, c = t
        t[i] = (c-b, c-a, a+b)[i]
        if not compatible(t[i], view.base[i], view.slots[i]):
            return None
    return tuple(t) if valid(t) else None


def candidates(row, slots, k):
    """Only a single changed prime is allowed. No lookup or height bound."""
    if valid(row):
        return (row,)
    a, b, c = row
    options = []
    for j, fixed in enumerate((c-b, c-a, a+b)):
        option = row[:j] + (fixed,) + row[j+1:]
        if not valid(option):
            continue
        for p in slots[j]:
            old, new = valuation(row[j], p), valuation(fixed, p)
            if (old != new and min(old, new) >= k and
                    row[j]//p**old == fixed//p**new):
                options.append(option)
                break
    if len(options) > 2:
        raise ArithmeticError("Repair bound violated")
    return tuple(options)


def question(options, c_slots):
    """A positive answer picks the high candidate, a negative the low."""
    x, y = options
    for p in c_slots:
        ex, ey = valuation(x[2], p), valuation(y[2], p)
        if ex != ey:
            return (p, min(ex, ey)+1), ((x, y) if ex < ey else (y, x))
    raise ArithmeticError("No separating threshold")


@lru_cache(65536)
def complete(view, bought):
    t = partial(view)
    for (p, i), e in zip(view.missing, bought, strict=True):
        t[i] *= p**(e-view.cap)
    full = tuple(t)
    return candidates(full, view.slots, view.cap), not valid(full)


def bank_scores(history):
    """Estimated discrepancy scores. No post-decision truth feedback."""
    result = []
    for j in range(4):
        alarms, explored, failures = (sum(block[j][i] for block in history) for i in range(3))
        result.append((alarms+1)/(25*len(history)+20) + (failures+1)/(explored+20))
    return result


def order(name, passes, views, history, completed):
    # Passes already have a shared random permutation. Study both that order
    # and a stable rank order, without sampling the same position twice.
    if name == "Cheapest":
        passes.sort(key=lambda i: len(views[i].missing))
    if name != "Compass":
        for i in passes:
            yield i, False
        return
    scores = bank_scores(history)
    ranked = deque(sorted(passes, key=lambda i: -scores[views[i].bank]))
    shuffled = deque(passes)
    used = set()
    for _ in passes:
        # Unaffordable candidates do not consume an exploration slot.
        explore = completed() % 5 == 0
        queue = shuffled if explore else ranked
        while queue[0] in used:
            queue.popleft()
        i = queue.popleft()
        used.add(i)
        yield i, explore


def decide(name, views, budget, seed, history, request):
    """One block. Each request buys either the remaining readings or one bit."""
    if name not in NAMES or len(views) != 100 or len(history) > 4:
        raise ValueError("Invalid block")
    rng = Random(seed)
    indices = list(range(len(views)))
    rng.shuffle(indices)
    results = [screen(v) for v in views]
    alarms, passes = [], []
    evidence = [[0, 0, 0] for _ in range(4)]
    for i in indices:
        if results[i] is None:
            alarms.append(i)
            evidence[views[i].bank][0] += 1
        else:
            passes.append(i)
    left = budget
    audits, bits, ties, challenges, disputes, explored = 0, 0, 0, 0, 0, 0

    def examine(i):
        nonlocal left, bits, ties
        v = views[i]
        left -= len(v.missing)
        options, inconsistent = complete(v, request((i,)))
        results[i] = None
        if len(options) == 1:
            results[i] = options[0]
        elif len(options) == 2:
            ties += 1
            if left >= PREMIUM:
                (p, h), choices = question(options, v.slots[2])
                left -= PREMIUM
                bits += 1
                results[i] = choices[request((i, p, h))]
        return inconsistent

    if name != "Screen":
        for i in alarms:
            if left >= len(views[i].missing):
                examine(i)
    if name == "Challenge":
        for i in passes:
            if left < PREMIUM:
                break
            p, _, e = rng.choice(views[i].initial)
            h = max(e, views[i].cap+1)
            left -= PREMIUM
            bits += 1
            challenges += 1
            if request((i, p, h)) != (e >= h):
                results[i] = None
                disputes += 1
    elif name in ("Random", "Cheapest", "Compass", "Certify"):
        if name == "Certify":
            for i in passes:
                results[i] = None
        for i, explore in order(name, passes, views, history, lambda: audits):
            if left < PREMIUM:
                break
            if left < len(views[i].missing)+PREMIUM:
                continue
            inconsistent = examine(i)
            audits += 1
            disputes += inconsistent
            if explore:
                explored += 1
                counts = evidence[views[i].bank]
                counts[1] += 1
                counts[2] += inconsistent

    if name == "Compass" and explored != (audits+4)//5:
        raise ValueError("Random audit cadence drifted")
    metrics = dict(extra=budget-left, alarms=len(alarms), audits=audits, explored=explored,
                   ties=ties, bits=bits, challenges=challenges, disputes=disputes)
    return results, tuple(map(tuple, evidence)), metrics
