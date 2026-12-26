"""Enumerate all anonymous wirings of a perfect panel and their possible paid questions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path


HERE = Path(__file__).resolve().parent


def insist(ok, message):
    if not ok:
        raise ValueError(message)


def bits(mask):
    while mask:
        first = mask & -mask
        yield first.bit_length()-1
        mask ^= first


class Panel:
    def __init__(self, n):
        insist(n in (4, 8), "Expected four or eight families")
        self.n, self.names = n, tuple(range(n))
        self.edges = list(combinations(self.names, 2))
        self.index = {e: i for i, pair in enumerate(self.edges) for e in (pair, pair[::-1])}
        # Fix the position of name zero by symmetry. A letter level k
        # represents a nonsingleton class of 2^k settings.
        rows = set()
        for p in permutations(range(1, n)):
            address = (0,)+p
            rows.add(bytes((address[i] ^ address[j]).bit_length() for i, j in self.edges))
        self.tables = sorted(rows, key=lambda w: (self.mates(w), w))
        insist(len(self.tables) == (3 if n == 4 else 315), "Wrong number of wirings")
        self.all = (1 << len(self.tables))-1
        self.questions = []
        self.answers = []
        self.levels = []
        for e, (i, j) in enumerate(self.edges):
            masks = tuple(sum(1 << k for k, w in enumerate(self.tables) if w[e] == level)
                          for level in range(1, n.bit_length()))
            self.levels.append(masks)
            # There are at most three exterior sizes. Every nonconstant
            # binary question is an equality test or its complement.
            for h, mask in enumerate(masks[:1] if n == 4 else masks, 1):
                self.questions.append((i, j, 1 << h))
                self.answers.append(mask)
        self.first = sum(1 << i for i in range(0, len(self.tables), 3))
        self.covers = []
        self.hazards = []
        for i, j in self.edges:
            seen = defaultdict(lambda: [0, 0])
            for k, row in enumerate(self.tables):
                for b, p in enumerate((i, j)):
                    exterior = tuple(row[self.index[p, q]] for q in self.names if q not in (i, j))
                    seen[exterior][b] |= 1 << k
            self.hazards.append([(a, b) for a, b in seen.values() if a and b])
        for group in combinations(self.names, n//2):
            internal = tuple(self.index[e] for e in combinations(group, 2))
            allowed = self.all
            for e in internal:
                allowed &= ~self.levels[e][0]
            # group lists the families left with only 2f+1 copies.
            self.covers.append((group, internal, allowed))

    def mates(self, row):
        return tuple(e for e, v in enumerate(row) if v == 1)

    def readings(self, k, i, private):
        return tuple(private if i == j else self.tables[k][self.index[i, j]]+1
                     for j in self.names)

    def matching_count(self, worlds):
        if self.n == 4:
            return worlds.bit_count()
        return ((worlds | (worlds >> 1) | (worlds >> 2)) & self.first).bit_count()

    def placements(self, worlds, robust=False):
        danger = {}
        for lows, internal, allowed in self.covers:
            if worlds & ~allowed:
                continue
            if robust:
                for edge in internal:
                    if edge not in danger:
                        danger[edge] = any(worlds & a and worlds & b for a, b in self.hazards[edge])
                    if danger[edge]:
                        break
                else:
                    yield lows
            else:
                yield lows

    def done(self, worlds, target):
        if target == "tree":
            return worlds.bit_count() == 1
        if target == "matching":
            return self.matching_count(worlds) == 1
        insist(target in ("place", "exterior"), "Unknown calibration task")
        return next(self.placements(worlds, target == "exterior"), None) is not None

    @lru_cache(50000)
    def signature(self, worlds):
        # A reachable set is the intersection of the answer conditions
        # along its path. Pairwise supports therefore determine it fully.
        colors = [sum(1 << k for k, mask in enumerate(masks) if mask & worlds)
                  for masks in self.levels]
        matrix = [[colors[self.index[i, j]] if i != j else 0 for j in self.names]
                  for i in self.names]
        by_row = defaultdict(list)
        for i, row in enumerate(matrix):
            by_row[tuple(sorted(row))].append(i)

        def visit(groups):
            if not groups:
                return b"", ()
            choices, seen = [], []
            for i in groups[0]:
                if any(all(matrix[i][j] == matrix[p][j] for j in self.names if j not in (i, p))
                       for p in seen):
                    continue
                seen.append(i)
                row, rest = [], []
                for group in groups:
                    parts = defaultdict(list)
                    for j in group:
                        if j != i:
                            parts[matrix[i][j]].append(j)
                    for color, block in sorted(parts.items()):
                        row.extend([color]*len(block))
                        rest.append(block)
                tail, order = visit(rest)
                choices.append((bytes(row)+tail, (i,)+order))
            return min(choices)

        return visit([by_row[k] for k in sorted(by_row)])
