"""Brute force oracle and disjoint period witness adapted from two Flash proposals.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run56.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how contradictions combine and use them to challenge a confident forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from itertools import product,combinations
from collections import Counter


def worlds(d,p,spec,events,targets):
    counts = Counter()
    for m,limit in spec:
        for base in product((-1,1),repeat=d):
            for r in range(min(limit,d*m)+1):
                for choice in combinations(range(d*m),r):
                    def value(t):
                        z = base[t%d]*p**((t//d)%2)
                        return -z if t%(d*m) in choice else z
                    if all(value(t)==x for t,x in events):
                        counts[tuple(value(t) for t in targets)] += 1
    return counts


def controls():
    e = [(0,1),(1,1),(2,-1),(3,-1)]
    targets = [4,5]
    # Four descriptions, a single forced future. Distinguish multiplicity
    # of latent hypotheses from diversity of the projected sign sequences.
    if worlds(2,1,[(1,2),(2,2)],e,targets)!=Counter({(1,1):4}) or worlds(2,1,[(1,1),(2,1)],e,targets):
        raise AssertionError("multiplicity")
    return [(684,-1),(685,1),(741,1),(798,1),(855,-1),(856,-1)]
