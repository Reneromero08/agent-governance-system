"""Verify anonymous questions, remaining error budgets, and concrete faulty runs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import cache, lru_cache
from hashlib import sha256
from itertools import accumulate, combinations
from math import comb

from capacity import check, continue_after, execute


@cache
def lower(n, t, f):
    """Try all placements of the excess at the pivot using explicit Boolean words."""
    base = 2*f+1
    # Width base+t always suffices by the incremental bound. Stop once
    # even saving the full t cannot improve on an already known price.
    price = (base+1)*(n-1)+base
    for c in range(base, base+t+1):
        slots = sum(f < w.bit_count() < c-f for w in range(1 << c))
        price = min(price, (base+1)*(n-1)+c-min(t, slots))
        if slots >= t:
            return price
    raise ValueError("No complete code")


def certify(table, plan, t):
    """Verify all pivot strings, and all continuations by distance inequalities."""
    n, q, f = len(table), plan.q, plan.f
    check(0 <= q < n and len(plan.stock) == n and len(plan.words) == 2*n, "Malformed policy")
    check(sum(plan.stock) == lower(n, t, f), "Suboptimal purchase")
    check(plan.stock[q] == len(plan.tests), "Spent pivot")
    check(min(plan.stock) >= 2*f+1, "Understocked")
    for label, word in enumerate(plan.words):
        i = label//2
        cell = (1 << (label % 2)) if q == i else table[q][i]
        received = 0
        for k, test in enumerate(plan.tests):
            check(cell & test in (0, cell), "Pivot leaks the wiring")
            received |= int(bool(cell & test)) << k
        check(word == received, "Declared response differs from the predicates")
    # Every subsequent query uses only the known private markers.
    check(all(row[i] == 3 if p == i else row[i] > 0 and not row[i] & 3
              for p, row in enumerate(table) for i in range(n)), "Private test leaked")

    stats = Counter()
    for y in range(1 << len(plan.tests)):
        stats["words"] += 1
        stage = continue_after(plan, y)
        errors = [f-(y ^ w).bit_count() for w in plan.words]
        live = [a for a, left in enumerate(errors) if left >= 0]
        if not live:
            check(stage is None, "Unexpected stage")
            continue
        check(stage and tuple(errors) == stage.margins and tuple(live) == stage.live,
              "Missing label")
        stats["reachable"] += 1
        # A private marker for x is one on precisely those copies if x
        # is the target. Two labels have disjoint one-sets, including
        # the surviving pivot label with an empty one-set. The two
        # smallest slacks check *every* pair in linear time.
        markers = stage.markers
        check(min(markers) >= 0 and markers[2*q] == markers[2*q+1] == 0, "Bad marker")
        first = second = 1 << 32
        for a in live:
            slack = markers[a]-errors[a]
            if slack < first:
                first, second = slack, first
            elif slack < second:
                second = slack
        check(first+second >= 0, ("Marker distance", y))
        stats["distances"] += comb(len(live), 2)
        # Any tie has used all faults. Independently check a full
        # zero-error decision tree on the *superset* of prefix candidates.
        pending = set(live)
        remaining = list(plan.stock)
        remaining[q] -= len(plan.tests)
        for x, count in enumerate(markers):
            remaining[x//2] -= count
        for i in stage.scan:
            check(2*i in pending and 2*i+1 in pending and i != q, "Invalid membership test")
            pending.difference_update((2*i, 2*i+1))
            remaining[i] -= 2
        last = stage.default
        if last == q:
            check(len(pending) == 1 and next(iter(pending))//2 == q, "Unresolved pivot")
        else:
            check(pending == {2*last, 2*last+1}, "Unresolved peer")
            remaining[last] -= 1
        check(min(remaining) >= 0, ("Overspent on continuation", y))
    return stats


def replay(table, plan):
    """Concrete transcripts for every set of up to f faulty installed copies."""
    stage = lru_cache(None)(lambda y: continue_after(plan, y))
    offset = [0]+list(accumulate(plan.stock))
    paths = Counter()
    digest = sha256()
    n = len(table)
    for label in range(2*n):
        target = label//2
        for bad in (subset for count in range(plan.f+1)
                    for subset in combinations(range(offset[-1]), count)):
            used = [0]*n
            trace = bytearray()

            def answer(p, mask):
                index = offset[p]+used[p]
                used[p] += 1
                check(used[p] <= plan.stock[p], "Execution overspent")
                cell = table[p][target] if p != target else 1 << (label % 2)
                check(cell & mask in (0, cell), "Unstable reply in replay")
                bit = int(bool(cell & mask)) ^ int(index in bad)
                trace.extend((p, mask, bit))
                return bit

            check(execute(plan, stage, answer) == label, ("Wrong output", label, bad))
            digest.update(bytes((label, len(bad), *bad))+trace)
            paths[sum(used)] += 1
    check(sum(paths.values()) == 2*n*sum(comb(offset[-1], i) for i in range(plan.f+1)),
          "Incomplete assignment coverage")
    return dict(assignments=sum(paths.values()), min=min(paths), max=max(paths),
                digest=digest.hexdigest())
