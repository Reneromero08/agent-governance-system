"""Check integer likelihoods by enumerating paths and reconstruct the purchase log.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from itertools import combinations, product
from math import prod

import numpy as np

from buyer import ARMS, CAP, PROB, UP, WHERE
from outcomes import unpack
from source import (HOME, PERMS, POPULATIONS, REPS, SEED, TWINS, check, digest, encode,
                    library, lines, projections, read, seal, source_hashes)


def replay_losses():
    first, _ = projections()
    result = []
    for code, (middle, masks) in enumerate(library()):
        losses = []
        for action in first:
            total = 0
            for i, j in product(range(2), repeat=2):
                rows = [h for h in range(8) if (action >> h & 1, middle >> h & 1) == (i, j)]
                counts = [[sum(col >> h & 1 == y for h in rows) for y in range(2)] for col in first]
                best = max(counts, key=min)
                for y, count in enumerate(best):
                    if not count:
                        total |= 1 << (i+2*j+4*y)
            losses.append(total)
        check(losses == masks, "Different loss set")
        check(sum((x == 0) << j for j, x in enumerate(losses)) == code, "Bad latent profile")
        result.append(losses)
    return result


def independent(lost):
    weights = {}
    for (menu, seen), idx in WHERE.items():
        counts = []
        for p in POPULATIONS:
            counts.append(sum(prod(4096-(8-lost[row][i].bit_count())**4 if seen >> i & 1 else
                                   (8-lost[row][i].bit_count())**4 for i in range(3) if menu >> i & 1)
                              for row in p))
        check(np.array_equal(np.asarray(counts)/(4*4096**menu.bit_count()), PROB[idx]), "Bad likelihood")
        if menu != 7:
            check(len({counts[POPULATIONS.index(p)] for p in TWINS}) == 1, "Partial distinction")
        weights[menu, seen] = counts
    goals = [set((1, 2, 4)).issubset(s) for s in POPULATIONS]
    check(list(UP) == goals, "Upgrade definition changed")
    classes = []
    for k in (1, 2, 3):
        groups = {}
        for i, support in enumerate(POPULATIONS):
            key = tuple(v[i] for (m, _), v in weights.items() if m.bit_count() <= k)
            groups.setdefault(key, []).append(support)
        mixed = [g for g in groups.values() if len({goals[POPULATIONS.index(s)] for s in g}) == 2]
        classes.append(dict(width=k, distinct=len(groups), ambiguous=mixed))
    check(classes[1]["ambiguous"] == [list(TWINS)] and classes[2]["distinct"] == 70, "Different twins")
    return weights, [i for i, good in enumerate(goals) if good], classes


def verdict(w, positives):
    mass = sum(w)
    yes = sum(w[i] for i in positives)
    check(mass > 0, "Zero evidence")
    return 0 if 100*yes <= mass else 1 if 100*yes >= 99*mass else None


def verify(write=False):
    lost = replay_losses()
    weights, positive, classes = independent(lost)
    rng = np.random.default_rng(SEED)
    count = len(POPULATIONS)*REPS
    charts = rng.integers(6, size=count, dtype=np.uint8)
    coins = rng.integers(8, size=(count, 72, 13), dtype=np.uint8)
    steps = runs = 0
    for i, (raw, log) in enumerate(zip(lines("records.jsonl"), lines("decisions.jsonl"), strict=True)):
        idx, perm, outcomes = raw
        check(idx == i == log[0] and perm == int(charts[i]), "Different stream")
        support = POPULATIONS[i % 70]
        for j, bits in enumerate(coins[i].tolist()):
            w = support[bits[0] & 3]
            failures = sum(1 << k for k, a in enumerate(PERMS[perm])
                           if any(lost[w][a] >> x & 1 for x in bits[1+4*k:5+4*k]))
            check(failures == int(outcomes[j]), "Unpaid data changed")
        for arm, (answer, reason, trace) in zip(ARMS, log[1:], strict=True):
            current, used = [1]*70, 0
            for t, (menu, observed) in enumerate(unpack(trace)):
                check(verdict(current, positive) is None, "Missed stop")
                check(int(outcomes[t]) & menu == observed, "Unobserved packet")
                check(menu.bit_count() <= dict(single=1, pair=2, all=3, choose=3)[arm], "Ineligible menu")
                check(arm != "all" or menu == 7, "Incorrect control")
                used += menu.bit_count()
                current = [a*b for a, b in zip(current, weights[menu, observed], strict=True)]
                steps += 1
            check(used <= CAP and verdict(current, positive) == answer, "Invalid integer decision")
            check(reason == ("confident" if answer is not None else "budget") and
                  (answer is not None or used == CAP), "Unexpected stopping condition")
            runs += 1
    check(runs == count*4, "Missing records")
    record = dict(hashes=source_hashes(HOME, ["results.json", "audit_packets.py"]), steps=steps, runs=runs,
                  classes=classes, loss_masks=lost, potential_packets=count*72*3)
    seal("audit.json", encode(record), write)
    print("Integer decisions", runs, steps, [c["distinct"] for c in classes], digest("audit.json"), flush=True)
