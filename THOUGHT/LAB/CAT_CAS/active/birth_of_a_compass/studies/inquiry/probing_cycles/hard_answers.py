"""Check hard calibration replies using full address permutations on real trees.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from hashlib import sha256
from itertools import combinations, permutations
from random import Random

from question_plan import LONG, SHORT, YES, bits, insist
from octets import read_chart, size
from replay_stock import observed


def assignment(r, indices, kind, shift=0):
    n = size(r)
    ordinary = [(v+x, v+y) for v in range(0, n, 8) for x, y in ((0, 6), (4, 2))]
    if kind == "far":
        # Alternate between the two halves. For r = 5 this allows
        # two disjoint comparisons to cross the root simultaneously.
        ordinary = [v for pair in zip(ordinary[:n//8], ordinary[n//8:], strict=True) for v in pair]
    elif kind == "both":
        ordinary[:2] = [(0, 1), (2, 3)]
    elif kind == "eight":
        ordinary[:2] = [(0, 4), (2, 3)]
    else:
        insist(kind == "two", "Unknown witness")
        ordinary[:2] = [(6, 1), (0, 4)]
    pairs = dict(zip(indices, ordinary[:r], strict=True))
    addresses = [pairs[i][side] for side in (0, 1) for i in range(r)]
    spare = sorted(set(range(n))-set(addresses))
    perm = tuple(addresses+spare[shift:]+spare[:shift])
    insist(sorted(perm) == list(range(n)), "Not a wiring")
    return perm


class Hard:
    """Common root overlap plus two ways of imitating a partner at an unasked cell."""
    def __init__(self, r, rig):
        self.r = r
        n = size(r)
        rng, digest = Random(12159100+r), sha256()
        self.count = 0
        def read(indices, kind, shift=0):
            perm = assignment(r, indices, kind, shift)
            row = observed([read_chart(perm, rig, rng, digest)])
            self.count += 1
            i, j = indices[:2]
            for v in range(r):
                short = (kind == "both" and v in (i, j)) or (kind == "eight" and v == j)
                insist(row[r+v][v] == (SHORT if short else LONG), "Wrong partner")
                for u in range(r):
                    if v == u:
                        continue
                    value = row[r+v][u] & YES
                    wanted = ({"two": SHORT, "eight": LONG}.get(kind, 0)
                              if (v, u) == (i, j) else 0)
                    insist(value == wanted, "Changed extra comparison")
            return row

        def names(i, j):
            return (i, j)+tuple(v for v in range(r) if v not in (i, j))

        root = 1 << n.bit_length()
        far = [read(names(i, j), "far") for i, j in combinations(range(r), 2)]
        far.extend(read(names(0, 1), "far", t) for t in range(1, n-2*r))
        for q in range(n):
            for x in range(r):
                if q not in (x, r+x):
                    insist(any(row[q][x] == root for row in far), "Missing root overlap")
        for i, j in combinations(range(r), 2):
            read(names(i, j), "both")
        for i, j in permutations(range(r), 2):
            for k in ("eight", "two"):
                read(names(i, j), k)
        self.record = dict(permutations=self.count, observed=digest.hexdigest())

    def challenge(self, planner):
        """Check every diagonal set. Unasked arrows inside it are removed.

        The address checks above establish the common and bridge letters
        once for every possible index, independently of graph names.
        Remaining paid off-diagonal cells each delete at most one arrow.
        """
        p = planner.p
        insist(p.r == self.r, "Wrong library")
        best = p.full
        opt = []
        for d in range(p.full+1):
            unmarked = p.full ^ d
            hard = planner.cells(p.full, d)[0]
            if hard:
                insist(unmarked.bit_count() >= 2, "No way to set a needed short pair")
                for i, row in enumerate(p.rows):
                    for j in bits(row):
                        if d >> j & 1 and not d >> i & 1:
                            insist(unmarked ^ (1 << i), "No short companion")
            price = d.bit_count()+hard
            if price < best:
                best, opt = price, []
            if price == best:
                opt.append(d)
        insist(best == planner.cost(p.full, 0), "Subset optimum differs")
        return opt


def unrestricted(r):
    """At five pairs, even one exact external frequency can erase at most
    one arrow in the lower certificate. Verify all distinct additional
    probes, using symmetry only for unassigned names.
    """
    insist(r == 5, "Finite full-frequency check is sized for five")
    n = size(r)
    root = n//2
    base, special = set(), set()
    for order in permutations(range(r)):
        perm = assignment(r, order, "far")
        base.add(tuple(z//root for z in perm[:r]))
        # Allow every label order on the single-arrow layout.
        perm = assignment(r, order, "eight")
        special.add((*order[:2], tuple(z//root for z in perm[:r])))

    # A long-pair diagonal probe gets frequency 8. Its lower certificate
    # is Hard.challenge with exactly one mark. A probe between different
    # indices or involving free names gets the exact root frequency.
    counts = dict(diagonal=0, different=0, free=0)
    def label(x):
        return x % r if x < 2*r else x-r
    for x, y in combinations(range(n), 2):
        a, b = label(x), label(y)
        if a == b:
            counts["diagonal"] += 1
            continue
        counts["different" if b < r else "free"] += 1
        def feasible(sides, edges):
            # Each half has at least six spare leaves. At most three free
            # names need placement in each such witness.
            free = sorted({z for pair in edges for z in pair if z >= r})
            if not free:
                return all(sides[u] != sides[v] for u, v in edges)
            for mask in range(1 << len(free)):
                def color(z):
                    return sides[z] if z < r else (mask >> free.index(z)) & 1
                if all(color(u) != color(v) for u, v in edges):
                    return True
            return False
        # All other external targets must still share the root at every
        # nonpartner. These may be different compatible addressings.
        for q in range(n):
            for i in range(r):
                if label(q) != i:
                    insist(any(feasible(side, [(a, b), (label(q), i)]) for side in sorted(base)),
                           ("No root witness", x, y, q, i))
        for i, j in permutations(range(r), 2):
            if {i, j} != {a, b}:
                insist(any(feasible(side, [(a, b)]) for u, v, side in sorted(special)
                           if (u, v) == (i, j)), ("No bridge", x, y, i, j))
    return counts
