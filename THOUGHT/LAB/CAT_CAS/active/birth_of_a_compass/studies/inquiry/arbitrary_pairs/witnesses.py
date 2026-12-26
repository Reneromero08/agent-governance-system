"""Realize two-pair overlaps and the exceptional three-pair cycle on the tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 seek a cheaper calibration using arbitrary pairs of the original observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations
from random import Random

import census  # registers the preceding experimental modules
from cycles import brute, exceptional, squares, triangles
from layouts import neighbors, require
from octets import read_chart
from replay_stock import observed


ORDINARY = ((0, 6), (4, 2))
SHORT_HEAD = ((0, 4), (2, 3))
LONG_HEAD = ((6, 1), (0, 4))
TRIPLE = ((0, 4), (2, 3), (6, 1))


def edges(order):
    return tuple(zip(order, order[1:]+order[:1], strict=True))


class Charts:
    def __init__(self, rig):
        self.rig = rig
        self.rng = Random(12161701)
        self.digest = sha256()
        self.total = 0

    def read(self, r, groups, slots, arcs, shift=0):
        n = (r-3)*8
        locations = {}
        for k, group in enumerate(groups):
            template = slots if not k else ORDINARY
            require(len(group) <= len(template), 'Too many pairs')
            for i, pair in zip(group, template[:len(group)], strict=True):
                locations[i] = tuple(8*k+v for v in pair)
        low = [locations[i][0] for i in range(r)]
        high = [locations[i][1] for i in range(r)]
        free = sorted(set(range(n))-set(low+high))
        # Preserve even the octet of every free name under a local swap.
        if shift:
            width = 8-2*len(groups[0])
            free[:width] = free[shift:width]+free[:shift]
        perm = low+high+free
        require(sorted(perm) == list(range(n)), "Address collision")
        chart = read_chart(perm, self.rig, self.rng, self.digest)
        self.total += 1
        for i in range(n):
            for q in range(n):
                if q != i:
                    require(chart[2*i][q] == 1+(perm[i] ^ perm[q]).bit_length(),
                            "Anonymous count disagrees with address")
        for i in range(r):
            for j in range(r):
                hit = chart[2*j][r+i] in (2, 4)
                require(hit == (i == j or (i, j) in arcs), "Off-record cell")
        return chart

    def pair(self, r):
        rest = tuple(range(2, r))
        groups = ((0, 1),)+tuple(rest[i:i+2] for i in range(0, len(rest), 2))
        plain = observed([self.read(r, groups, ORDINARY, (), shift) for shift in (0, 2)])
        # Test the first four free positions after swapping halves locally.
        require(all(plain[q][0] & plain[q][1] for q in range(2, 8*(r-3))
                    if q not in (r, r+1)), "Outside overlap")
        short = self.read(r, groups, SHORT_HEAD, ((0, 1),))
        long = self.read(r, groups, LONG_HEAD, ((0, 1),))
        require(short[0][r] == short[2][r] == 4 and short[2][r+1] == 2,
                "Missing long overlap or incoming short diagonal")
        require(long[0][r] == long[2][r+1] == 4 and long[2][r] == 2,
                "Missing short off-diagonal")
        return dict(frequency_if_head_unchecked=8, frequency_if_head_checked=2)

    def triple(self, order):
        x, = set(order) & {1, 2}
        y, = set(order) & {5, 6}
        z, u = 3-x, 11-y
        charts = []
        for k in range(3):
            turn = order[k:]+order[:k]
            for shift in (0, 1):
                groups = (turn, (z, u), (3,), (4,))
                charts.append(self.read(7, groups, TRIPLE, edges(order), shift))
        # At the third index the other two can have the same negative
        # letter in *different* ordinary layouts.
        for groups in (((0, x), (z, u), (3, y), (4,)),
                       ((x, y), (z, 0), (3, u), (4,))):
            charts.append(self.read(7, groups, ORDINARY, ()))
        for chart in charts:
            for i, j in permutations(range(5), 2):
                want = (6 if (i < 3) != (j < 3) else
                        5 if {i, j} in ({1, 2}, {3, 4}) else None)
                for a in (i, i+7):
                    for b in (j, j+7):
                        letter = chart[2*a][b]
                        require(letter == want if want else letter <= 5, "Inconsistent split")
        table = observed(charts)
        for i, j in edges(order):
            for q in range(32):
                if q not in (i, j, j+7):
                    require(table[q][i] & table[q][j], ("Failed circuit", i, j, q))

    def exceptions(self):
        rows = squares(7)
        graph = neighbors(4, exceptional())
        templates = Counter()
        lost = 0
        for p in brute(graph, rows):
            lost += 1
            choices = list(triangles(p, rows))
            require(len(choices) == 2, "Missing repair")
            for order in choices:
                require(all(rows[p[i]] >> p[j] & 1 for i, j in edges(order)), "Forbidden arrow")
                if order not in templates:
                    self.triple(order)
                templates[order] += 1
        require(lost == 504, "Exceptional labeling count")
        return dict(graph=list(graph), lost=lost,
                    witnesses={"".join(map(str, k)): v for k, v in sorted(templates.items())})
