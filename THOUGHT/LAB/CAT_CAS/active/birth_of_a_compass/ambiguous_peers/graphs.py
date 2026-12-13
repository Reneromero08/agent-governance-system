"""Compare recursive separation with an independent induced-path census.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a common decision through ambiguous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated anonymous finite panels, private markers and faulty replies
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations

from resolve import check


def panel(g, h=None):
    """Two observers, four peers. Give each edge a unique shared letter."""
    table = [[3 if i == p else (12, 20, 24)[i % 3] for i in range(6)]
             for p in range(6)]
    for p, graph in enumerate((g, 63 ^ g if h is None else h)):
        cells, x = [0]*4, 4
        for j, (a, b) in enumerate(combinations(range(4), 2)):
            if graph >> j & 1:
                cells[a] |= x
                cells[b] |= x
                x <<= 1
        for i, v in enumerate(cells):
            while v.bit_count() < 3:
                v |= x
                x <<= 1
            table[p][i+2] = v
        table[p][1-p] = x-4
    return table


def components(rows, group):
    while group:
        part = group & -group
        pending = part
        while pending:
            k = pending & -pending
            pending ^= k
            new = rows[k.bit_length()-1] & group & ~part
            pending |= new
            part |= new
        yield part
        group ^= part


def census():
    """No installed banks here. Compare two independent tests on every subset."""
    result, digest = [], sha256()
    for m in range(2, 7):
        edges = list(combinations(range(m), 2))
        full = (1 << m)-1
        fours = [(sum(1 << i for i in vs), vs)
                 for vs in combinations(range(m), 4)]
        hist, paths, subsets = Counter(), Counter(), 0
        for graph in range(1 << len(edges)):
            row = [0]*m
            for j, (i, k) in enumerate(edges):
                if graph >> j & 1:
                    row[i] |= 1 << k
                    row[k] |= 1 << i
            other = [full ^ x ^ (1 << i) for i, x in enumerate(row)]
            banned = [mask for mask, vs in fours
                      if sorted((row[j] & mask).bit_count() for j in vs) == [1, 1, 2, 2]]
            paths[str(len(banned))] += 1

            @cache
            def separates(mask):
                if mask.bit_count() <= 1:
                    return True
                for axis in (row, other):
                    parts = list(components(axis, mask))
                    if len(parts) > 1 and all(map(separates, parts)):
                        return True
                return False

            best = 0
            for mask in range(1, full+1):
                valid = separates(mask)
                check(valid == all(mask & a != a for a in banned), (m, graph, mask))
                if valid:
                    best = max(best, mask.bit_count())
                subsets += 1
            hist[str(m-best)] += 1
            digest.update(bytes([m, best, len(banned)])+graph.to_bytes(2, "little"))
            separates.cache_clear()
        result.append(dict(m=m, graphs=sum(hist.values()), subsets=subsets,
                           exclusions=dict(hist), path_counts=dict(paths)))
    return dict(rows=result, digest=digest.hexdigest())
