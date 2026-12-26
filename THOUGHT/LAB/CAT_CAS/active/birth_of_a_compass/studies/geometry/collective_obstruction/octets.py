"""Certify feasible calibration answers with concrete address permutations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 measure the cost of hiding the wiring when ambiguous comparisons form cycles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
from pathlib import Path
from random import Random
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"calibration_stock"))
from stock_model import Bench, bench, insist, pop
from replay_stock import observed

YES = (1 << 2) | (1 << 4)


def size(r):
    return 1 << (4*r-1).bit_length()


def envelope(r, arcs, extra=None):
    """Outer supports. Do not give the policy any address witnesses."""
    n = size(r)
    external = (1 << (n.bit_length()+1))-4
    table = [[3 if q == i else external for i in range(n)] for q in range(n)]
    for i in range(r):
        for j in range(r):
            if (i, j) in arcs and not (extra is not None and (i, j) == (0, 1)):
                continue
            positive = i == j or ((i, j) == (0, 1) and extra is True)
            table[r+i][j] = table[j][r+i] = YES if positive else external ^ YES
    return tuple(map(tuple, table))


def order(r, i, j, kind, shift=0):
    """Put a designated pair in the first octet or across the root."""
    n = size(r)
    slots = [v+x for v in range(0, n, 8) for x in (0, 2)]
    # Pairs of addresses are (A, B), in the order i, j.
    spots = {"apart": ((0, 1), (n//2, n//2+1)),
             "cross": ((0, 6), (4, 2)),
             "arrow": ((0, 4), (2, 3))}[kind]
    rest = [v for v in slots if (v not in (0, n//2) if kind == "apart" else v >= 8)]
    names = [i, j]+[k for k in range(r) if k not in (i, j)]
    pairs = dict(zip(names, spots+tuple((v, v+1) for v in rest[:r-2]), strict=True))
    used = [pairs[k][side] for side in range(2) for k in range(r)]
    free = sorted(set(range(n))-set(used))
    perm = tuple(used+free[shift:]+free[:shift])
    insist(sorted(perm) == list(range(n)), "Not an address permutation")
    return perm


def read_chart(perm, rig, rng, digest):
    """Assign fresh, private alphabets. Decode by counts after restoration."""
    n = len(perm)
    depth = n.bit_length()-1
    letters = [rng.sample(range(256), depth+2) for _ in range(n)]
    for names in letters:
        names[:2] = sorted(names[:2])
    # Count common prefix bits directly, independent of the slot recipes.
    addresses = [f"{i:0{depth}b}" for i in perm]
    def code(i, q):
        return 1+depth-next(k for k in range(depth) if addresses[i][k] != addresses[q][k])
    raw = tuple(bytes(letters[q][x % 2 if q == x//2 else code(x//2, q)]
                      for q in range(n)) for x in range(2*n))
    data = rig.store(raw)
    digest.update(bytes(perm)+b"".join(data))
    decode = []
    for column in zip(*data):
        counts = Counter(column)
        insist(sorted(counts.values()) == [1]+[1 << k for k in range(depth+1)], "Bad counts")
        decode.append({v: j for j, v in enumerate(sorted(counts, key=lambda z: (counts[z], z)))})
    return tuple(tuple(decode[q][z] for q, z in enumerate(row)) for row in data)


def inside(small, large):
    return len(small) == len(large) and all(
        0 < v and not v & ~bound for row, limits in zip(small, large, strict=True)
        for v, bound in zip(row, limits, strict=True))


def check_letters(r, arcs, witness, outer):
    """Concrete sufficient facts for Cycles.Witness, Outside and Tests.

    Letter 4 occurs at distance level 3. The root letter occurs when
    two names sit in opposite halves. These intersections can use
    different worlds. Local and Private are checked in read_chart and
    observed. A and B have inverse partner maps by construction.
    """
    n = size(r)
    root = 1 << n.bit_length()
    near = 1 << 4
    insist(inside(witness, outer), "Inner supports escaped calibration")
    for i, j in combinations(range(n), 2):
        pool = witness[i][j]
        insist(pool == witness[j][i], "Asymmetric external observations")
        if i < r <= j < 2*r:
            edge = (j-r, i)
            if i == j-r:
                insist(pool & near and outer[i][j] == YES, "Missing diagonal")
                continue
            if edge in arcs:
                insist(pool & near, "Missing imitation")
            else:
                insist(not outer[i][j] & YES, "Unconstrained negative")
        elif i < 2*r:
            insist(pool & near, "A named observer cannot imitate its partner")
        insist(pool & root, "Missing common root letter")


class Library:
    """Common legal worlds plus one additional legal world per omitted test."""
    def __init__(self, r, rig, seeds):
        self.r = r
        n = size(r)
        rng = Random(seeds+r)
        digest = sha256()
        ordinary = [order(r, i, j, kind) for i, j in combinations(range(r), 2)
                    for kind in ("apart", "cross")]
        ordinary.extend(order(r, 0, 1, "apart", shift) for shift in range(1, n-2*r))
        def read(perm):
            return read_chart(perm, rig, rng, digest)
        self.base = observed(read(perm) for perm in ordinary)
        insist(inside(self.base, envelope(r, set())), "Illegal common witness")
        self.delta = {}
        for edge in permutations(range(r), 2):
            chart = observed([read(order(r, *edge, "arrow"))])
            insist(inside(chart, envelope(r, {edge})), "Illegal supplemental witness")
            i, j = edge
            insist(chart[r+i][j] & YES, "No second answer on omitted edge")
            self.delta[edge] = [(q, k, v) for q, row in enumerate(chart)
                                for k, v in enumerate(row) if v & ~self.base[q][k]]
        self.record = dict(common=len(ordinary), supplemental=len(self.delta),
                           n=n, chart_digest=digest.hexdigest())

    def witnesses(self, arcs):
        merged = [list(row) for row in self.base]
        for edge in arcs:
            for q, k, v in self.delta[edge]:
                merged[q][k] |= v
        return tuple(map(tuple, merged))
