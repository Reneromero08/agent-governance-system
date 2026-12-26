#!/usr/bin/env python3
"""Unknown totals from static comparisons. The hypothesis sees lower bounds only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -W error resource_replay.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish shared influence from absolute capacity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic observers and priced interventions, no hardware claim
Research-Gate: diagnostic retrospective replay only, no optimization
"""

import itertools
from collections import Counter
from math import lcm, prod
from random import Random

import experiment as e
import invent as I
import rig


def choose(X):
    """Keep minimal subsets with constant positive sums only if they partition the observers."""
    same = []
    for s in range(1, 255):
        sums = {sum(v for j, v in enumerate(x) if (s >> j) & 1) for x in X}
        if len(sums) == 1 and min(sums) > 0:
            same.append((s, min(sums)))
    minimal = {s: h for s, h in same if not any(t != s and t & s == t for t, _ in same)}
    return (
        minimal
        if sum(minimal) == 255
        and sum(s.bit_count() for s in minimal) == 8
        and all(not (a & b) for a in minimal for b in minimal if a != b)
        else {}
    )


def check(row, H):
    return all(
        sum(v for i, v in enumerate(row) if (s >> i) & 1) <= b for s, b in H.items()
    )


def trial(i, row, panel, general, cost, stats):
    rng = Random(724300 + i)
    laws = rig.instrument_bank(97, [Random(82101 + i * 2), Random(82102 + i * 2)])

    def read(k, stage, limit=4):
        journal = []
        dark = set()
        L = 1

        def get(w, part):
            r = rig.purchase(w, row, k, laws[prod(w)])
            cost[stage, part] += r.pulses
            cost[stage, "bits"] += r.bits
            cost[stage, "queries"] += 1
            journal.append((w, r))
            return r.signal

        for m in panel:
            ans = get((m,), "initial")
            if ans == I.DARK:
                dark.add(m)
            else:
                assert ans == I.MATCH
                L = lcm(L, m)
        steps = 0
        while steps < limit:
            w = I.construct("Open", panel, 97, L, dark)
            if w is None:
                break
            ans = get(w, "extra")
            if ans == I.DIFFER:
                return L, journal
            if ans == I.DARK:
                dark.add(prod(w))
            else:
                L = lcm(L, prod(w))
                steps += 1
        return 0, journal

    _, template = read(0, "setup")
    # world generator uses these scales to plant recoverable contributions; no template passed to learner
    L = lcm(*(prod(w) for w, r in template[: len(panel)] if r.signal == I.MATCH))
    sc = []
    for w, r in template[len(panel) :]:
        if r.signal == I.MATCH:
            sc.append(L)
            L = lcm(L, prod(w))
    unit = sc[0]
    groups = [[0, *sc[:3]], [0, unit, unit, sc[3]]]
    ids = list(range(8))
    rng.shuffle(ids)
    targets = {
        sum(1 << k for k in ids[4 * j : 4 * j + 4]): sum(g)
        for j, g in enumerate(groups)
    }

    def batch(kind):
        v = [0] * 8
        for j, g in enumerate(groups):
            c = g.copy()
            if kind in ("redistributed", "general"):
                z = sum(g) // unit
                a = [0] + sorted(rng.choices(range(z + 1), k=3)) + [z]
                c = [(b - t) * unit for t, b in itertools.pairwise(a)]
            rng.shuffle(c)
            for p, n in zip(ids[4 * j : 4 * j + 4], c):
                v[p] = n
        if kind == "overt":
            v[v.index(0)] = sc[-1]
        if kind == "alias":
            v[v.index(0)] = e.SATURATED
        return [read(n, kind)[0] for n in v]

    if general:
        guess = choose([batch("general") for _ in range(10)])
        stats["recovered"] += guess == targets
        stats["abstain"] += not guess
        stats["wrong"] += bool(guess and guess != targets)
        for m in range(2, 98):
            twins = []
            for d in (0, e.SATURATED):
                r = rig.purchase((m,), row, d, laws[m])
                twins.append(r)
                cost["all", "queries"] += 1
                cost["all", "bits"] += r.bits
                cost["all", "extra"] += r.pulses
            assert twins[0] == twins[1]
            stats["pairs"] += 1
        return
    trained = [batch("train") for _ in range(10)]
    H = choose(trained)
    stats["recovered"] += H == targets
    stats["abstain"] += not H
    stats["largest"] = max(stats["largest"], max(targets.values()).bit_length())
    for kind in ["repeat", "redistributed", "overt", "alias"]:
        for _ in range(4):
            y = batch(kind)
            if H:
                stats[kind + "_" + "falsify"] += not check(y, H)
                stats[kind + "_" + "fit"] += {
                    s: sum(v for j, v in enumerate(y) if (s >> j) & 1) for s in H
                } == H
    z, j = read(0, "verify0", 999)
    t, twin = read(e.SATURATED, "verifyTwin", 999)
    assert j == twin and z == t == 0
    stats["identical"] += 1
    # independent negative control. reshuffle the same 8 readings across groups every round
    for v in trained:
        rng.shuffle(v)
    stats["falsegroup"] += bool(choose(trained))


def run():
    result = {}
    for general in (False, True):
        cost = Counter()
        stats = Counter()
        for i, (_, _, row, panel) in enumerate(e.populations()):
            trial(i, tuple(row), tuple(panel), general, cost, stats)
        result["redistributed" if general else "structured"] = {
            "scores": stats,
            "meter": {
                stage: {
                    k: cost[stage, k] for k in ("initial", "extra", "queries", "bits")
                }
                for stage, _ in cost
            },
        }
    return result
