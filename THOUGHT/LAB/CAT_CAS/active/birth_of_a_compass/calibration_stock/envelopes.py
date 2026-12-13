"""Exhaust all maximal wiring sets permitting one through four families at base stock.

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
from itertools import combinations

from stock_model import bits, insist, links, supports


def prune(candidates, population):
    """Containment preserves every earlier pair constraint."""
    containing = [[] for _ in population]
    result = []
    for w in sorted(candidates, key=lambda s: (-s.bit_count(), s)):
        if not w:
            continue
        first = (w & -w).bit_length()-1
        if any(w & bigger == w for bigger in containing[first]):
            continue
        for k in bits(w):
            containing[k].append(w)
        result.append(w)
    return result


def maximal(p, low):
    kept = [p.all]
    for i, j in combinations(low, 2):
        # Two disjoint nonempty subsets of three sizes have a singleton
        # on at least one side. Choose its receiver, side and letter.
        options = {p.levels[p.index[u, q]][level] & ~p.levels[p.index[v, q]][level]
                   for u, v in ((i, j), (j, i)) for q in p.names if q not in (i, j)
                   for level in range(3)}
        kept = prune({a & b for a in kept for b in options}, p.tables)
    return kept


def check_maximal(charts, low, proposed):
    """Recompute using full predicate subsets, actual column values and reversed pairs."""
    keep = [frozenset(range(len(charts)))]
    for i, j in reversed(list(combinations(low, 2))):
        allowed = set()
        for q in range(8):
            if q in (i, j):
                continue
            for mask in range(1, 7):
                choice = frozenset(k for k, chart in enumerate(charts)
                                   if mask >> (chart[2*i][q]-2) & 1 and
                                   not (mask >> (chart[2*j][q]-2) & 1))
                allowed.add(choice)
        family = {w & candidate for w in keep for candidate in allowed}
        family.discard(frozenset())
        keep = []
        for w in sorted(family, key=len, reverse=True):
            if not any(w <= other for other in keep):
                keep.append(w)
    insist(len(proposed) == len(keep) and {frozenset(bits(w)) for w in proposed} == set(keep),
           "Missing maximal support set")


def exhaust(p, replay):
    data = {}
    for r in range(1, 5):
        low = tuple(range(r))
        kept = maximal(p, low)
        check_maximal(replay.lab.charts, low, kept)
        depths, sizes, totals = Counter(), Counter(), Counter()
        digest = sha256()
        for w in kept:
            graph = links(supports(p, w))
            insist(all(e in graph for e in combinations(low, 2)), "Constraint dropped")
            score = replay.panel(p, w, low)
            insist(score["base"] == 16-r and score["worst"] <= 8, "Wrong stock or depth")
            sizes[w.bit_count()] += 1
            depths[score["worst"]] += 1
            totals.update(cases=1, indexed_wirings=w.bit_count(),
                          base_paths=score["paths"], one_fault_paths=score["fault_paths"])
            digest.update(w.to_bytes(40, "little"))
        data[r] = dict(depths=depths, sizes=sizes, totals=totals, sha256=digest.hexdigest())
    return data
