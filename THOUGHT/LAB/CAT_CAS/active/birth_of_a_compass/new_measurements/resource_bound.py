#!/usr/bin/env python3
"""Exact zero certificates under an externally guaranteed sum bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error resource_replay.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish shared influence from absolute capacity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic observers and priced interventions, no hardware claim
Research-Gate: diagnostic retrospective replay only, no optimization
"""

from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
from math import gcd, lcm, prod
from random import Random

import experiment as e
import invent as I
import rig


def measure(id, row, panel, typ, policy):
    a, _b, _ = row
    laws = rig.instrument_bank(97, [Random(531200 + 2 * id), Random(531201 + 2 * id)])

    @lru_cache(None)
    def ask(word, remainder):
        return rig.purchase(word, row, remainder, laws[prod(word)])

    def buy(word, k):
        # Shifts differing by a multiple of the product produce identical local pulse traces.
        m = prod(word)
        r = ask(word, k % m)
        assert r.signal == (
            I.DARK if gcd(a, m) != 1 else I.DIFFER if k % m else I.MATCH
        )
        return r

    # Every shift in the batch is a multiple of the usable old period.
    init = [buy((m,), 0) for m in panel]
    L0 = lcm(*(m for m, r in zip(panel, init) if r.signal == I.MATCH))
    L = L0
    dark = {m for m, r in zip(panel, init) if r.signal == I.DARK}
    K = Counter([0] * 128 + [1] * 64 + [2] * 32 + [4] * 16 + [12] * 16)
    if typ == "fresh":
        K = Counter([0] * 128 + Random(90457 + id).choices(range(1, 32), k=128))
    budget = sum(k * v for k, v in K.items()) + (64 if typ == "slack" else 0)
    if typ == "fresh":
        budget = 2560
    assert sum(k * v for k, v in K.items()) <= budget
    assert sum(K.values()) == 256
    cost = old = sum(x.pulses for x in init) * 256
    paid = 0
    spent = 0
    out = {}
    while True:
        n = sum(K.values())
        d = L // L0
        false = n - K[0]
        assert all(k % d == 0 for k in K)
        for label, res in [("mean", budget), ("history", budget - spent)]:
            upper = min(n, res // d)
            assert upper >= false
            if upper == 0:
                assert false == 0
                out.setdefault(label, (cost, paid))
        if len(out) == 2:
            break
        word = I.construct(policy, panel, 97, L, dark)
        assert word
        m = prod(word)
        for k, v in list(K.items()):
            r = buy(word, k * L0)
            cost += v * r.pulses
            paid += v
            if r.signal == I.DIFFER:
                assert L % m != 0
                spent += v * d
                del K[k]
            if r.signal == I.DARK:
                dark.add(m)
        if m not in dark:
            L = lcm(L, m)
    return old, out


def exhaustive():
    """Independent enumeration of all triples with total at most 28."""
    checks = 0
    for tests in [(2, 3, 4, 5), (4, 6, 5), (3, 6, 4), (2, 4, 8), (6, 5, 7)]:
        for size in range(1, len(tests) + 1):
            periods = [lcm(*tests[:i]) for i in range(size + 1)]

            def fail(x, tests=tests, size=size):
                return next((i for i, m in enumerate(tests[:size]) if x % m), size)

            groups = defaultdict(dict)
            for values in product(range(29), repeat=3):
                n = sum(values)
                if n > 28:
                    continue
                h = tuple(map(fail, values))
                false = sum(x > 0 and f == size for x, f in zip(values, h))
                g = groups[h]
                g[n] = max(g.get(n, 0), false)
            for h, g in groups.items():
                worst = -1
                for cap in range(29):
                    worst = max(worst, g.get(cap, -1))
                    if worst < 0:
                        continue
                    spent = sum(periods[f] for f in h if f < size)
                    assert worst == min(h.count(size), (cap - spent) // periods[-1])
                    checks += 1
    return checks


def run():
    result = {"triples": exhaustive()}
    for kind in ["structured", "slack", "fresh"]:
        totals = Counter()
        for i, (_, _, row, panel) in enumerate(e.populations()):
            opts = {
                p: measure(i, tuple(row), tuple(panel), kind, p)
                for p in ("Open", "Next")
            }
            totals["initial"] += opts["Open"][0]
            for rule in ["mean", "history"]:
                for p, (_, observed) in opts.items():
                    pulses, paid = observed[rule]
                    totals[p + "_" + rule] += pulses
                    totals[p + "_" + rule + "_added_widths"] += paid
                totals["best_" + rule] += min(o[rule][0] for _, o in opts.values())
        result[kind] = totals
    return result
