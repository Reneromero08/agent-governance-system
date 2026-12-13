"""Verify every reachable reply using independently reconstructed anonymous charts.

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
from hashlib import sha256

from stock_model import bits, build, insist


def observed(charts):
    """Compute supports from the calibrated letters in each actual instrument."""
    pooled = None
    for chart in charts:
        n = len(chart[0])
        if pooled is None:
            pooled = [[0]*n for _ in range(n)]
        insist(len(chart) == 2*n and len(pooled) == n, "Wrong chart dimensions")
        for x, row in enumerate(chart):
            i = x//2
            for q, letter in enumerate(row):
                if q == i:
                    insist(letter == x % 2, "Wrong private marker")
                else:
                    insist(letter >= 2 and chart[x ^ 1][q] == letter, "External inconsistency")
                pooled[q][i] |= 1 << letter
    insist(pooled is not None, "Empty panel")
    return tuple(map(tuple, pooled))


def verify(table, bank, packet):
    """Check all paths, including honest branches that switch wiring at every step."""
    n = len(table)
    words = iter(packet)
    count = Counter()
    depths = Counter()

    def visit(candidates, stock, cost):
        q = next(words)
        insist(candidates, "Unreachable action")
        if q >= 128:
            insist(candidates == {q-128}, "Incorrect decision")
            count[q-128] += 1
            depths[cost] += 1
            return
        mask = next(words)
        insist(q < n and stock[q] > 0 and 0 < mask < (1 << (n.bit_length()+1)),
               "Bad query or insufficient bank")
        rest = list(stock)
        rest[q] -= 1
        children = (set(), set())
        for x in candidates:
            actual = (1 << (x % 2)) if q == x//2 else table[q][x//2]
            for z in bits(actual):
                children[mask >> z & 1].add(x)
        for child in children:
            visit(child, rest, cost+1)

    insist(len(bank) == n and all(row[i] == 3 for i, row in enumerate(table)), "Bad roster")
    visit(set(range(2*n)), bank, 0)
    insist(next(words, None) is None and len(count) == 2*n, "Invalid program length")
    # For f=1, two extra copies per family ask the one-hot marker
    # questions. The two possible responses to a marker depend only
    # on the target and whether that copy failed.
    bill = sum(bank)+2*n
    assignments = 0
    paths = 0
    for x, base_paths in count.items():
        honest = 1 << x
        for bad in range(-1, bill):
            received = honest ^ ((1 << bad) if 0 <= bad < 2*n else 0)
            if received.bit_count() == 1:
                insist(received.bit_length()-1 == x, "Bad early decode")
                paths += 1
            else:
                insist(0 <= bad < 2*n, "Fallback still faces an error")
                paths += base_paths
            assignments += 1
    return dict(base=sum(bank), one=bill, labels=len(count), worst=max(depths),
                paths=sum(count.values()), unequal=sum(c > 1 for c in count.values()),
                assignments=assignments, fault_paths=paths)


class Replay:
    def __init__(self, lab):
        self.lab = lab
        self.packets = sha256()

    def measure(self, expected, actual, low, *, equal=True, width=None):
        insist(expected == actual, "Calibrated supports do not match observations")
        bank = tuple(1 if i in low else 2 for i in range(len(actual)))
        code = build(expected, low, equal=equal, width=width)
        insist(code, ("Missing construction", low))
        program, = self.lab.rig.store((code,))
        self.packets.update(bytes(bank)+program)
        result = verify(actual, bank, program)
        if equal:
            insist(not result["unequal"], "Wiring leaks through the transcript")
        return result

    def panel(self, p, w, low):
        from stock_model import supports
        actual = observed(self.lab.charts[i] for i in bits(w))
        return self.measure(supports(p, w), actual, low)
