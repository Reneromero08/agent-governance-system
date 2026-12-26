"""Plan calibration using only the existing stock, names and reported answers.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from functools import lru_cache
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"collective_obstruction"))
from octets import Bench, YES, bench, insist, pop
from stock_model import bits

SHORT = 1 << 2
LONG = 1 << 4


class Problem:
    """Infer the matching and the orientation in public name order."""
    def __init__(self, n, low, answers):
        self.n = n
        self.names = tuple(sorted(low))
        r = self.r = len(low)
        self.full = (1 << r)-1
        insist(len(set(low)) == r and all(0 <= k < n for k in low), "Bad placement")
        ledger = {}
        partner = {}
        for x, y, positive in answers:
            if y in low:
                x, y = y, x
            insist(x in low and y not in low and 0 <= y < n and (y, x) not in ledger
                   and positive in (0, 1), "Bad record")
            ledger[y, x] = positive
            if positive:
                insist(x not in partner, "Nonunique positive")
                partner[x] = y
        self.partners = tuple(partner[x] for x in self.names)
        insist(len(set(self.partners)) == r and all(q in self.partners for q, _ in ledger),
               "Ambiguous match")
        self.rows = tuple(sum(1 << j for j, x in enumerate(self.names)
                              if (q, x) not in ledger) for q in self.partners)
        insist(all(not self.rows[j] >> i & 1 for i, row in enumerate(self.rows)
                   for j in bits(row)), "Original switching placement infeasible")

    def ask(self, i, j, mask):
        return self.partners[i], self.names[j], mask

    def transactions(self, d, cells):
        return (tuple(self.ask(i, i, SHORT) for i in bits(d)) +
                tuple(self.ask(i, j, LONG if d >> i & 1 else YES) for i, j in cells))


class Planner:
    """Backwards-order DP and the best completion price with known long pairs."""
    def __init__(self, problem):
        self.p = problem
        rows = problem.rows

        @lru_cache(None)
        def cells(live, long):
            if not live:
                return 0, -1
            # Pick the LAST in a linear order. Buy the remaining backward arcs.
            return min(((rows[i] & live & (~long if long >> i & 1 else -1)).bit_count()
                        + cells(live ^ (1 << i), long & ~(1 << i))[0], i)
                       for i in bits(live))

        @lru_cache(None)
        def cost(live, long):
            direct = cells(live, long)[0]
            if direct <= 1 or live == long:
                return direct
            return min(direct, 1+min(cost(live, long | (1 << i))
                                    for i in bits(live ^ long)))

        self.cells = cells
        self.cost = cost

    def finish(self, live, long):
        result = []
        while live:
            _, i = self.cells(live, long)
            js = self.p.rows[i] & live & (~long if long >> i & 1 else -1)
            result.extend((i, j) for j in bits(js))
            live ^= 1 << i
            long &= live
        return tuple(result)

    def fixed(self):
        full = self.p.full
        long = 0
        while self.cells(full, long)[0] > self.cost(full, long):
            i = next(i for i in bits(full ^ long)
                     if 1+self.cost(full, long | (1 << i)) == self.cost(full, long))
            long |= 1 << i
        return long, self.finish(full, long)

    def clear(self):
        self.cells.cache_clear()
        self.cost.cache_clear()
