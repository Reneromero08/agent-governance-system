"""Check transmitted plans through the support table, stock and fault schedules.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer adaptive measurements when signals have no shared reference
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous synthetic panels with calibrated supports and private markers
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import accumulate, combinations
from math import comb
from random import Random
from struct import pack

from project import check


def projected(table, plan):
    """Follow both replies at every node, without the optimizer's pruning."""
    f = plan.f
    axes = set(plan.axes)
    front = set(plan.screened)
    peers = set(plan.low)
    check(len(axes)+len(front)+len(peers) == len(table) and
          axes | front | peers == set(range(len(table))), "Partition")
    check(all(c >= 2*f+1 for c in plan.stock), "Private stock")
    check(all(plan.stock[i] == 2*f+1+int(i in front) for i in peers | front),
          "Ordinary stock")
    for p in peers | front:
        outside = {s for k, s in enumerate(table[p]) if k != p}
        check(len(outside) == 1 and next(iter(outside)).bit_count() == 1,
              "Ordinary exterior")
        check(all(table[j][p].bit_count() == 1 for j in axes), "Unstable location")
    counts = Counter()

    def audit(node, stock, alive, pool):
        counts["nodes"] += 1
        if not isinstance(node[0], int):
            if alive:
                check(not pool and list(alive) == node[1:] and node[0] == "label", "Conflict")
            elif pool:
                check(len(pool) == 1 and node == ["peer", min(pool)], "Two peers")
            else:
                check(node == ["empty"], "Phantom leaf")
            return
        p, mask, zero, one = node
        check(p in axes and stock[p] > 0, "Question stock")
        stock = stock.copy()
        stock[p] -= 1
        costs = {}
        for label, budget in alive.items():
            i, x = divmod(label, 2)
            cell = (1 << x) if i == p else table[p][i]
            check(cell & mask in (0, cell), "Wiring leak")
            costs[label] = int(bool(cell & mask))
        for bit, child in enumerate((zero, one)):
            following = {u: k-int(costs[u] != bit) for u, k in alive.items()
                         if k or costs[u] == bit}
            honest = {i for i in pool if bool(table[p][i] & mask) == bit}
            audit(child, stock, following, honest)

    audit(plan.tree, plan.stock, {2*p+x: f for p in axes for x in (0, 1)}, peers)
    return counts["nodes"]


def deferred(table, plan):
    p, q, f = plan.first, plan.second, plan.f
    check(set([p, q]+plan.peers) == set(range(len(table))) and
          len(plan.peers) == len(table)-2, "Grid partition")
    check(plan.stock[q] == len(plan.columns) == 2*f+2 and
          all(plan.stock[i] == 2*f+1 for i in plan.peers), "Second width")
    check(all(mask & 3 == 2 for mask in plan.columns), "Private code")
    paths = set()
    for i, (x, word) in zip(plan.peers, plan.words, strict=True):
        check(all(table[a][i].bit_count() == 1 for a in (p, q)), "Location")
        code = sum(2**b for b, m in enumerate(plan.columns) if m & table[q][i])
        check(x == table[p][i] and word == code and word.bit_count() == f+1, "Exterior code")
        masks = dict(plan.routes)[word]
        bits = tuple(bool(m & x) for m in masks)
        check((word, bits) not in paths, "Fiber collision")
        paths.add((word, bits))
    check(len(dict(plan.routes)) == len(plan.routes) and
          all(len(masks)+f+1 <= plan.stock[p] for _, masks in plan.routes), "Deferred stock")
    for r in range(f+1):
        check(r+1+2*(f-r)+1 <= plan.stock[p] and 2*(f-1)+2 <= 2*f+1,
              "First positive branch")
    return len(paths)


def replay(table, plan, respond, sample=None):
    """Exhaust the indicated serial subsets, or sample by target and fault count."""
    starts = list(accumulate(plan.stock, initial=0))
    n, f, total = len(table), plan.f, starts[-1]
    rng = Random(sample)
    hist, digest = Counter(), sha256()
    for target in range(2*n):
        i, x = divmod(target, 2)
        for k in range(f+1):
            if sample is None or not k:
                cases = combinations(range(total), k)
            else:
                prefix = starts[plan.first]
                second = starts[plan.second]
                cases = sorted({tuple(range(p, p+k)) for p in (prefix, second, starts[i])}
                               | {tuple(sorted(rng.sample(range(total), k))) for _ in range(3)})
            for faults in cases:
                used = [0]*n
                trace = bytearray()

                def answer(p, test):
                    cell = (1 << x) if p == i else table[p][i]
                    check(cell & test in (0, cell), "Wiring leak")
                    serial = starts[p]+used[p]
                    used[p] += 1
                    check(used[p] <= plan.stock[p], ("Overspent", target, p, faults))
                    bit = int(bool(cell & test)) ^ int(serial in faults)
                    trace.extend(pack("<IBI", p, bit, test))
                    return bit

                result = respond(plan, answer)
                check(result == target, ("Decode", target, result, faults))
                digest.update(pack("<II"+"I"*k, target, k, *faults)+trace)
                hist[sum(used)] += 1
    if sample is None:
        check(sum(hist.values()) == 2*n*sum(comb(total, j) for j in range(f+1)),
              "Missing trials")
    return dict(assignments=sum(hist.values()), minimum=min(hist), maximum=max(hist),
                digest=digest.hexdigest(), exhaustive=sample is None)
