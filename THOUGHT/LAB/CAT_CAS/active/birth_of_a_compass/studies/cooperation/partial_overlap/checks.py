"""Verify local transcripts, cross-check all orders, and replay physical copies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price complementary measurements under partial overlap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic coordinate panels with reliable calibration and private binary markers
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import accumulate, combinations, permutations
from math import comb
from struct import pack

from partial import check, respond


@cache
def price(k, size, f):
    """Compute both capacities by counting explicit binary strings."""
    c = 2*f+2
    while True:
        usable = sum(f < v.bit_count() < c-f for v in range(1 << c))
        # Fix the low f+1 bits to zero in the all-negative branch.
        delayed = sum(not (v & ((1 << (f+1))-1)) for v in range(1 << c))
        if usable >= k and delayed >= size:
            return c
        c += 1


def all_orders(sizes, supports, anchored, f):
    """Work directly on generator indices and sets of letters."""
    r = len(sizes)
    best = 10**9
    for order in permutations(range(r)):
        total = discount = 0
        for j, p in enumerate(order):
            union = {0}
            for q in order[j+1:]:
                union.update(supports[p, q])
            cost = price(sizes[p], len(union), f)
            total += cost
            if not anchored:
                # Identify a pair explicitly, then recount distinct values.
                for x in union-{0} or {1}:
                    reduced = {v if v != x else 0 for v in union}
                    alt = price(sizes[p]-1, len(reduced), f)
                    discount = max(discount, cost-alt)
        best = min(best, total-discount)
    return best


def verify(table, plan):
    """Certify every possible first yes position including false positives."""
    n, f = len(table), plan.f
    check(sorted(plan.order+plan.peers) == list(range(n)), "Partitions")
    check(len(plan.stock) == n and len(plan.order) == len(plan.blocks) == len(plan.symbols),
          "Length")
    check(all(v == 3 if i == p else v > 0 and not (v & 3)
              for p, row in enumerate(table) for i, v in enumerate(row)), "Private markers")
    check(min(plan.stock) == 2*f+1, "Underpayment")
    live = set(range(n))
    signature = {i: [] for i in plan.peers}
    stats = Counter(plans=1)
    for j, p in enumerate(plan.order):
        live.remove(p)
        c = plan.stock[p]
        polls, branches, suffix, joined = plan.blocks[j]
        check(c >= 2*f+2 and len(polls) == len(branches) == f+1
              and all(mask & 3 == 3 for mask in polls), "Owner prefix")
        check(len(suffix)+len(polls) == c, "Delayed width")
        check(plan.symbols[j] == [table[p][i] for i in plan.peers], "Peer signal")
        for r, masks in enumerate(branches):
            check(len(masks)+r+1 == c and all(m & 3 == 2 for m in masks), "Owner suffix")
            check(len(masks) >= 2*(f-r)+1, "Two possible private labels")
        for i in sorted(live):
            cell = table[p][i]

            def replies(tests):
                check(all(cell & m in (0, cell) for m in tests), "Wiring leak")
                return tuple(int(bool(m & cell)) for m in tests)

            bits = replies(polls)
            truth = None
            for r, masks in enumerate(branches):
                word = replies(masks)
                errors = sum(bits[:r])+1-bits[r]
                # Triangle inequality to each possible surviving private word.
                dist = min(sum(word), len(word)-sum(word))
                check(errors+dist >= f-r+1, "Competing private and exterior labels")
                if errors == 0:
                    truth = (r, word)
                stats["branch_cells"] += 1
            if i in signature:
                check(cell.bit_count() == 1, "Unstable peer")
                if truth is None:
                    truth = (f+1, replies(suffix))
                signature[i].append(truth)
        stats["merges"] += int(bool(joined))
        stats["receivers"] += 1
    check(live == set(plan.peers), "Wrong survivors")
    # The same observed path cannot be honest for two ordinary peers.
    check(len({tuple(z) for z in signature.values()}) == len(live), "Honest collision")
    for d in range(1, f+1):
        check(2*(d-1+f-d)+2 <= 2*f+1, "Owner finish overdraw")
    check(not f or 2*(f-1)+2 <= min(plan.stock), "No room for tie")
    return stats


def replay(table, plan):
    n, f = len(table), plan.f
    starts = list(accumulate(plan.stock, initial=0))
    totals, paths, digest = Counter(), Counter(), sha256()
    for target in range(2*n):
        i, x = divmod(target, 2)
        for k in range(f+1):
            for faults in combinations(range(starts[-1]), k):
                used = [0]*n
                trace = bytearray()

                def answer(p, test):
                    cell = (1 << x) if p == i else table[p][i]
                    check(cell & test in (0, cell), "Wiring-dependent question")
                    serial = starts[p]+used[p]
                    used[p] += 1
                    check(used[p] <= plan.stock[p], "Overspent")
                    bit = int(bool(cell & test)) ^ int(serial in faults)
                    trace.extend(pack("<IBI", p, bit, test))
                    return bit

                check(respond(plan, answer) == target, ("Decode", target, faults))
                digest.update(pack("<II"+"I"*k, target, k, *faults)+trace)
                totals["coordinate" if i in plan.order else "ordinary"] += 1
                paths[sum(used)] += 1
    count = sum(paths.values())
    check(count == 2*n*sum(comb(starts[-1], k) for k in range(f+1)), "Missed a trial")
    return dict(assignments=count, min=min(paths), max=max(paths), digest=digest.hexdigest(),
                by_target=dict(totals))
