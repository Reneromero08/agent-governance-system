"""Compare exact recovery and the primary decision on four neighboring settings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B resolution.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 compare the number of installed observers for partial and full recovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: full recovery in a finite calibration study
"""
from functools import cache

from inspection import answer, require
from synthesis import decide


def assignments():
    # Two primary settings at each of two pivots 16 apart. A local bit
    # can vary freely on its own two, but is constant on the other two.
    masks = [[m for m in range(16) if (m >> 2) in (0, 3)],
             [m for m in range(16) if (m & 3) in (0, 3)]]

    @cache
    def can(full, counts, lives):
        if len({i if full else i % 2 for i, life in enumerate(lives) if life}) <= 1:
            return True
        for active in (0, 1):
            if counts[active] == 0:
                continue
            rest = list(counts)
            rest[active] -= 1
            for mask in masks[active]:
                for message in (0, 1):
                    child = tuple(max(0, life-(((mask >> i) & 1) != message))
                                  for i, life in enumerate(lives))
                    if not can(full, tuple(rest), child):
                        break
                else:
                    return True
        return False

    records = []
    for f in range(2):
        lives = (f+1,)*4
        for x in range(5):
            for y in range(5):
                task = can(False, (x, y), lives)
                full = can(True, (x, y), lives)
                floor = 2*f+1
                require(task == (min(x, y) >= floor), "Quartet primary threshold")
                require(full == (min(x, y) >= floor and x+y >= 2*floor+1),
                        "Quartet exact threshold")
                records.append(dict(f=f, copies=[x, y], primary=task, exact=full))
    return dict(records=records, subproblems=can.cache_info().currsize)


def adversary(tree):
    results = []
    for t in range(-15, 0):
        u = t+16
        log = []

        def contact(pivot, copy, code):
            reply = answer(pivot, code, u if pivot == t else t)
            log.append((pivot, copy, code, reply))
            return reply

        bit = decide(tree, contact)
        possible = []
        for d in (t, u):
            for a in (0, 32):
                errors = [(p, k) for p, k, code, b in log if answer(p, code, d+a) != b]
                if len(errors) <= 1:
                    possible.append(dict(d=d, a=a, changed=errors))
        require([case["d"] for case in possible] == [t, u] and
                {case["a"] for case in possible} == {32*bit}, "Lost the paired explanation")
        results.append(dict(pivots=[t, u], log=log, viable=possible, decision=32*bit))
    return results
