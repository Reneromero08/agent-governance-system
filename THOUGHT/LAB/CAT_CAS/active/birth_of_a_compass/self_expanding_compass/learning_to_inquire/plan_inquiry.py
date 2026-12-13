"""Construct a complete adaptive decision tree under a budget on every branch.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
from collections import Counter
from dataclasses import dataclass

from panels_inquiry import ODD


@dataclass(frozen=True)
class Menu:
    roles: tuple
    # Each question holds a public response partition and its physical address.
    questions: tuple
    budget: int


def shape(mask):
    return tuple((mask >> (2*i) & 3).bit_count() for i in range(4))


def menu(device):
    catalog = []
    for j, (decks, price) in enumerate(zip(device.decks, device.prices, strict=True)):
        for mask, subset in enumerate(ODD[1:], 1):
            response = tuple(128-2*(lamp & subset).bit_count() for lamp in decks)
            if len(set(response)) > 1:
                catalog.append((j, mask, price, response))
    return Menu(device.roles, tuple(catalog), device.budget)


def allowed(mask, patterns):
    return not mask or 0 in shape(mask) or shape(mask) in patterns


def decide(roles, live):
    results = {}
    for i in live:
        g, y = roles[i]
        if g in results and results[g] != y:
            return None
        results[g] = y
    return sorted(results.items())


def pairs(n):
    return n*(n-1)//2


def measures(roles, live):
    same = Counter(roles[i] for i in live)
    group = Counter(roles[i][0] for i in live)
    return (pairs(len(live)), sum(map(pairs, group.values())), sum(map(pairs, same.values())))


def split(q, live):
    bins = {}
    for i in live:
        bins.setdefault(q[3][i], []).append(i)
    return tuple((v, tuple(a)) for v, a in sorted(bins.items()))


def value(weights, counts, price):
    a, b, c, p = weights
    raw = a*counts[0]+b*counts[1]+c*counts[2]
    # Prices are one or two, exponents lie between -1 and 2.
    if price not in (1, 2):
        raise ValueError("Price")
    return raw*(4 if price == 1 else 1 << (2-p))


class Planner:
    def __init__(self, device):
        self.device = device
        self.cache = {}

    def options(self, live, budget):
        if (live, budget) not in self.cache:
            d = self.device
            here = measures(d.roles, live)
            options = []
            for k, q in enumerate(d.questions):
                if q[2] > budget:
                    continue
                parts = split(q, live)
                if len(parts) <= 1:
                    continue
                after = [measures(d.roles, row) for v, row in parts]
                benefit = tuple(t-sum(x[i] for x in after) for i, t in enumerate(here))
                options.append((k, parts, benefit))
            self.cache[live, budget] = options
        return self.cache[live, budget]

    def build(self, weights, patterns):
        d = self.device
        cost = [0, 0, 0]
        def step(live, budget):
            answer = decide(d.roles, live)
            if answer is not None:
                return ["output", [list(p) for p in answer]]
            ranked = []
            for k, parts, benefit in self.options(live, budget):
                q = d.questions[k]
                if allowed(q[1], patterns):
                    cost[0] += 1
                    ranked.append((value(weights, benefit, q[2]), -k, parts))
            if not ranked:
                cost[2] += 1
                return ["unresolved", list(live)]
            score, neg, blocks = max(ranked)
            address = d.questions[-neg]
            cost[1] += 1
            return ["query", -neg, [[v, step(sub, budget-address[2])] for v, sub in blocks]]
        tree = step(tuple(range(len(d.roles))), d.budget)
        return dict(tree=tree, work=cost, success=not cost[-1])
