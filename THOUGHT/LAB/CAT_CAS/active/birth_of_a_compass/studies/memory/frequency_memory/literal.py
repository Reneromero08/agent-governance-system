"""Enumerate every short ordered path without count compression or relabeling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube
"""
from collections import Counter
from functools import cache
from itertools import product

from history import EDGES, POPS, check
from optimum import decision, solve
from forward_counts import forward


def brute(prepared, horizon=4):
    @cache
    def help_mask(x, sequence):
        possible = {int({1, 2, 4} <= w) for w in POPS if x in w and
                    all(w.intersection(EDGES[e]) for e in sequence)}
        check(bool(possible), "Empty family")
        return len(possible) == 1

    def events(w):
        return [(x, EDGES.index(tuple(sorted((x, x ^ d))))) for x in sorted(w) for d in (1, 2, 4)]

    take = Counter()
    raw = 0
    for w in POPS:
        for path in product(events(w), repeat=horizon):
            sequence = tuple(e for x, e in path)
            for i, (x, e) in enumerate(path):
                if help_mask(x, sequence):
                    take[sequence[:i+1]] += 1
            raw += 1

    exact = solve(horizon, prepared)
    policy = {}
    for t in reversed(range(horizon)):
        for prefix in product(range(12), repeat=t+1):
            future = sum(policy[prefix+(e,)][0] for e in range(12)) if t+1 < horizon else 0
            policy[prefix] = max(take[prefix], future), take[prefix] >= future
            check(policy[prefix][1] == decision(exact, prefix[:-1], prefix[-1]), "Literal action")
    check(sum(policy[(e,)][0] for e in range(12)) == exact["value"], "Literal value")

    @cache
    def when(sequence):
        return next(t for t in range(horizon) if policy[sequence[:t+1]][1])

    counts, purchases, resolved = [], [0]*horizon, [0]*horizon
    for w in POPS:
        wins = 0
        for path in product(events(w), repeat=horizon):
            sequence = tuple(e for x, e in path)
            i = when(sequence)
            success = help_mask(path[i][0], sequence)
            wins += success
            purchases[i] += 1
            resolved[i] += success
        counts.append(wins)
    audit = forward(exact)
    check(counts == audit["by_world"] and purchases == audit["purchases"]
          and resolved == audit["resolved"], "Literal paths")
    return dict(paths=raw, decisions=len(policy), wins=sum(counts), horizon=horizon)
