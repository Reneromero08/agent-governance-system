"""Compute the eight-family tradeoff and the exact cost of extending old placements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 trade reliable calibration for installed copies while leaving the wiring hidden
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json

from stock_model import (PRIOR, Calibration, bits, calibration_leaves, choose, compiler,
                         independent, insist, links, supports)
from mobile import mobile_bound
from traces import repair, run


class Purchase(Calibration):
    def __init__(self, p, size):
        super().__init__(p, "inventory")
        self.size = size

    def impossible(self, worlds, d):
        return False

    def terminal(self, worlds):
        p = self.panel
        good = links(supports(p, worlds))
        return next(independent(good, p.names, self.size), None) is not None


def exclude(p, lab, size, depth):
    """Check a losing calibration graph by independently reading every column."""
    search = Purchase(p, size)
    insist(search.search(p.all, depth) is None, "Cheaper calibration exists")
    cells = [[sum(1 << k for k, chart in enumerate(lab.charts) if chart[2*i][j] == letter)
              for letter in (2, 3, 4)] for i, j in p.edges]
    union = [[sum(row[i] for i in bits(mask)) for mask in range(8)] for row in cells]
    index = {pair: e for e, pair in enumerate(p.edges)}
    probes = [[(index[tuple(sorted((i, q)))], index[tuple(sorted((j, q)))])
               for q in p.names if q not in (i, j)] for i, j in p.edges]
    banks = [tuple(index[pair] for pair in combinations(low, 2))
             for low in combinations(p.names, size)]

    @lru_cache(None)
    def fails(w):
        available = [sum(1 << a for a, value in enumerate(row) if value & w) for row in cells]
        conflict = [all(available[i] & available[j] for i, j in outside) for outside in probes]
        return all(any(conflict[e] for e in bank) for bank in banks)

    @lru_cache(None)
    def checked(w):
        key, perm = p.signature(w)
        insist(sorted(perm) == list(p.names), "Invalid calibration permutation")
        actual = p.all
        for (i, j), mask in zip(p.edges, key, strict=True):
            actual &= union[index[tuple(sorted((perm[i], perm[j])))]][mask]
        insist(actual == w, "Nonunique key")
        return key

    def lost(w, d):
        return (d, checked(w)) in search.failures if d else fails(w)

    counts = Counter()
    for (d, key), w in sorted(search.failures.items()):
        insist(0 < d <= depth and checked(w) == key and fails(w), "Premature stopping possible")
        counts["nodes"] += 1
        for choices in cells:
            for mask in choices:
                a, b = w & mask, w & ~mask
                if a and b:
                    insist(lost(a, d-1) or lost(b, d-1), "Unrefuted test")
                    counts["questions"] += 1
    insist(lost(p.all, depth), "Root missing")
    counts.update(excluded=depth, checked_keys=checked.cache_info().currsize)
    return counts


def evaluate_tree(p, replay, tree, cap, limit, old=None, fixed=False):
    observed = calibration_leaves(p, tree, replay.lab)
    covered = 0
    counts, shapes, changes = Counter(), Counter(), []
    for w, d in observed:
        insist(d <= limit and not w & covered, "Overrun or duplicate")
        covered |= w
        before = None
        if old is not None:
            bank, = {old[k][1] for k in bits(w)}
            before = tuple(q for q in p.names if bank[q] == 3)
        table = supports(p, w)
        low = choose(table, before, fixed)
        if before is not None:
            added = sorted(set(before)-set(low))
            freed = sorted(set(low)-set(before))
            insist(not fixed or not freed, "Relocation in fixed test")
            if added or freed:
                changes.append(dict(wirings=list(bits(w)), add=added, free=freed))
        record = replay.panel(p, w, low)
        bill = record["one"]
        count = w.bit_count()
        shapes[d, bill, count] += 1
        counts.update(endpoints=1, ambiguous=count if count > 1 else 0,
                      assignments=record["assignments"]*count,
                      base=count*record["labels"], switching=record["fault_paths"])
        counts["worst"] = max(counts["worst"], record["worst"])
    insist(covered == p.all and max(b for _, b, _ in shapes) == cap, "Missing or cheaper strategy")
    return dict(totals=counts, changes=changes, sha256=sha256(str(tree).encode()).hexdigest(),
                counts=[[*k, shapes[k]] for k in sorted(shapes)])


def compare(p, replay):
    base = Calibration(p, "exterior").construct(8)
    old = {}
    prior = run(p, replay.lab, base, {"plain": compiler()}, "original", old)
    previous = json.loads((PRIOR/"results.json").read_bytes())["runs"]["original"]
    insist(prior["sha256"] == previous["sha256"], "Changed baseline deployment")
    fixed = evaluate_tree(p, replay, base, 30, 8, old, True)
    movable = evaluate_tree(p, replay, base, 29, 8, old)
    leaves = calibration_leaves(p, base, replay.lab)
    exclusion = mobile_bound(p, leaves)
    result = {}
    for r in range(1, 5):
        k = 3*(r-1)
        plan = () if r == 1 else repair(p, base) if r == 4 else Purchase(p, r).construct(k)
        record = evaluate_tree(p, replay, plan, 32-r, k)
        if r > 1:
            record["lower"] = exclusion["calibration"] if r == 4 else exclude(p, replay.lab, r, k-1)
        result[k] = record
        print("Minimum", k, 32-r, record["totals"], flush=True)
    return dict(fixed=fixed, movable=movable, frontier=result)
