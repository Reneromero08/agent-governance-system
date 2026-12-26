"""Count every finite path for a scheduler with one remaining third-action measurement.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from hashlib import sha256
from itertools import product
import numpy as np

from edges import (COVER, EDGES, EVERY, HOME, POPS, POS, WITH, bounds, check, draws, encode,
                   mixed, seal, source_hashes, states)

HORIZON = 20


def setup():
    pool = states()
    index = {r: i for i, r in enumerate(pool)}
    pairs = [(r, w) for r in pool for w in range(70) if r >> w & 1]
    slot = {key: i for i, key in enumerate(pairs)}
    group = np.array([index[r] for r, w in pairs])
    starts = np.flatnonzero(np.r_[True, np.diff(group) != 0])
    events, receipt = draws()
    labels = np.asarray([sorted(POPS[w]) for r, w in pairs])
    edge = events[[w for r, w in pairs], :, 0].astype(int)
    succ = np.array([[slot[r & COVER[e], w] for e in actions]
                     for (r, w), actions in zip(pairs, edge.tolist())])
    certain = np.array([[int(not mixed(r & WITH[x])) for x in sorted(POPS[w])]
                        for r, w in pairs], dtype=object)
    check(len(pairs) == 54068 and index[EVERY] == 0, "Different starting states")
    return labels, edge, succ, certain, group, starts, receipt


def total(values):
    useful = sum(v for j, v in enumerate(values) if POS >> j & 1)
    return dict(all=sum(values), upgrade=useful, retain=sum(values)-useful)


def exact():
    labels, edge, succ, opened, group, starts, receipt = setup()
    n = len(group)
    rows = np.arange(n)[:, None]
    vertices = np.arange(12)//3
    left, right = np.asarray(EDGES).T
    blind = np.zeros(n, dtype=object)
    informed = np.zeros(n, dtype=object)
    rules, scores = [], {}
    for h in range(1, HORIZON+1):
        # opened[i,a] counts successful continuations of length h-1
        # after a full observation of vertex a in cell i. A cell
        # pairs the public family with the actual fixed population.
        # All arithmetic on path counts uses unbounded Python integers.
        def advantage(keep, aggregate):
            diff = np.zeros((n, 8), dtype=object)
            diff[rows, labels] = opened-keep[:, None]
            if aggregate:
                diff = np.add.reduceat(diff, starts, axis=0)
            return diff[:, left]+diff[:, right]

        # Sum both endpoint contributions, once per compatible
        # population for the blind reader and separately for the oracle.
        rule = advantage(blind, True) >= 0
        oracle = advantage(informed, False) >= 0
        rules.append(rule)
        take = opened[succ, vertices]
        first = take[:70].sum(axis=1).tolist()
        blind = np.where(rule[group[succ], edge], take, blind[succ]).sum(axis=1)
        informed = np.where(oracle[succ, edge], take, informed[succ]).sum(axis=1)
        check((informed >= blind).all() and (informed <= 12**h).all(), "Invalid upper bound")
        by_world = dict(first=first, selective=blind[:70].tolist(), oracle=informed[:70].tolist())
        scores[h] = dict(paths=12**h, counts={k: total(v) for k, v in by_world.items()})
        if h == HORIZON:
            scores[h]["by_world"] = by_world
        else:
            opened = np.stack([opened[succ, k].sum(axis=1) for k in range(4)], axis=1)
    return scores, np.stack(rules), receipt


def brute(scores, rules, length=3):
    # Enumerate literal profiles and hidden coordinates, with no recursion
    # or cell compression. Compare the first and selective schedulers.
    index = {r: i for i, r in enumerate(states())}
    seen = 0
    counts = [0, 0]
    for pop in POPS:
        outcomes = [(x, EDGES.index(tuple(sorted((x, x ^ d))))) for x in sorted(pop) for d in (1, 2, 4)]
        for samples in product(outcomes, repeat=length):
            seen += 1
            r, chosen = EVERY, None
            for t, (x, e) in enumerate(samples):
                r &= COVER[e]
                if chosen is None and rules[length-t-1, index[r], e]:
                    chosen = x
            check(chosen is not None, "Unspent option")
            counts[0] += not mixed(r & WITH[samples[0][0]])
            counts[1] += not mixed(r & WITH[chosen])
    check(counts == [scores[length]["counts"][k]["all"] for k in ("first", "selective")],
          "Different short histories")
    return seen


def report(write=False):
    scores, rules, receipt = exact()
    checked = brute(scores, rules)
    finalists = scores[HORIZON]
    _, hard = bounds()
    for j in hard:
        check(finalists["by_world"]["oracle"][j]*2 <= finalists["paths"], "Half bound")
    hashes = source_hashes(HOME, ["edges.json", "one_purchase.py"])
    record = dict(hashes=hashes, horizon=HORIZON, counts=scores, brute=checked, tape_receipt=receipt,
                  policy=sha256(rules.tobytes()).hexdigest())
    seal("one_purchase.json", encode(record), write)
    print("One purchase", {k: v["all"]/(70*12**HORIZON) for k, v in finalists["counts"].items()})
    return record
