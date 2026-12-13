"""Make public rank queries and retain the entire unresolved family of responses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from common import check, residual, span

SLOTS = 16
FULL = (1 << SLOTS)-1
BUDGET = 16384


def bits(s):
    while s:
        b = s & -s
        yield b.bit_length()-1
        s ^= b


def rotations(pattern):
    check(type(pattern) is int and 0 <= pattern <= FULL, "Bad program")
    return sorted({((pattern << k) | (pattern >> (SLOTS-k))) & FULL for k in range(SLOTS)})


class Exhausted(Exception):
    pass


class Survey:
    """The old single-omission feature on any named subset of the original rows."""
    def __init__(self, response, budget=BUDGET):
        check(0 < len(response) <= SLOTS and all(type(v) is int and v > 0 for v in response),
              "Unsupported response matrix")
        self.rows = tuple(response)
        self.full = (1 << len(response))-1
        self.ranks = {}
        self.memo = {}
        self.budget = budget

    def rank(self, mask):
        if mask not in self.ranks:
            if len(self.ranks) >= self.budget:
                raise Exhausted
            self.ranks[mask] = span([self.rows[i] for i in bits(mask)])
        return self.ranks[mask]

    def view(self, mask):
        if mask not in self.memo:
            check(0 <= mask <= self.full, "Unknown row")
            r = self.rank(mask)
            u = sum(1 << j for j in bits(mask) if self.rank(mask ^ (1 << j)) == r)
            self.memo[mask] = (u, mask.bit_count()-r)
        return self.memo[mask]

    def stable(self, mask):
        return bool(mask) and residual(self.rows, bits(mask)) == 0
