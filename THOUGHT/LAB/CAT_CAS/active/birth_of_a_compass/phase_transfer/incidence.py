"""Recover two incidence graphs without shared local tokens and fit an edge dictionary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_phase.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test relative phase updates and transfer of uncertain evidence
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous readings on the three-action cube
"""
from collections import Counter
from itertools import combinations, permutations
from random import Random
import numpy as np

from basis import ARITY, BOXES, EDGES, HOME, PINS, POPS, borrow, check, seal, source_hashes

SEED = 792310
PAIRS = tuple(combinations(range(12), 2))
MATCH = (10, 11)


def inverse(p):
    return tuple(p.index(i) for i in range(len(p)))


def compose(p, q):
    return tuple(q[x] for x in p)


def push_edges(edges, p):
    return tuple(tuple(sorted(p[x] for x in e)) for e in edges)


def from_reveals(joint):
    # A receives anonymous counts of a partial code and full profile.
    check(joint.shape == (12, 8), "A shape")
    return tuple(tuple(int(x) for x in np.flatnonzero(row)) for row in joint)


def from_repeats(joint):
    # B has no profile codes. Three mutually adjacent readings identify
    # a star because the underlying graph has no triangular faces.
    check(joint.shape == (12, 12) and np.array_equal(joint.T, joint), "B shape")
    high = max(int(joint[e, f]) for e, f in PAIRS)
    stars = tuple(triple for triple in combinations(range(12), 3)
                  if all(joint[e, f] == high for e, f in combinations(triple, 2)))
    check(len(stars) == 8, "No eight anonymous stars")
    edges = tuple(tuple(i for i, star in enumerate(stars) if e in star) for e in range(12))
    return edges, stars


def coordinates(edges, origin, order=None):
    # Local bit names come from the three neighbors of a chosen vertex.
    check(len(set(edges)) == 12 and all(len(e) == 2 for e in edges), "Not a simple graph")
    neighbors = [sorted(y for e in edges if x in e for y in e if y != x) for x in range(8)]
    check(all(len(row) == 3 for row in neighbors), "Wrong degree")
    order = order or neighbors[origin]
    check(sorted(order) == neighbors[origin], "Not a basis")
    labels = {origin: 0}
    for i, x in enumerate(order):
        labels[x] = 1 << i
    for x, y in combinations(order, 2):
        common = set(neighbors[x]).intersection(neighbors[y])-{origin}
        check(len(common) == 1, "Broken face")
        labels[common.pop()] = labels[x]+labels[y]
    for x in set(range(8))-labels.keys():
        labels[x] = 7
    p = tuple(labels[x] for x in range(8))
    check(len(set(p)) == 8 and all((p[a]^p[b]).bit_count() == 1 for a, b in edges), "Noncube")
    return p


def charts(edges):
    for x in range(8):
        for order in permutations(sorted(y for e in edges if x in e for y in e if y != x)):
            yield coordinates(edges, x, order)


def translations(a, b):
    frame = coordinates(a, 0)
    for chart in charts(b):
        image = compose(frame, inverse(chart))
        match = tuple(b.index(edge) for edge in push_edges(a, image))
        yield image, match


def fits(dictionary, paired):
    return [(p, mapping) for p, mapping in dictionary
            if all(mapping[a] == b for a, b in paired)]


def register():
    # Physical labels exist in the evaluator only. Each instrument's
    # token order stays fixed as the relative physical frame varies.
    r = Random(SEED)
    va = tuple(r.sample(range(8), 8))
    ea, eb = (tuple(r.sample(range(12), 12)) for _ in range(2))
    a = np.zeros((12, 8), dtype=np.uint8)
    b = np.zeros((12, 12), dtype=np.uint8)
    for w in POPS:
        draws = [(EDGES.index(tuple(sorted((x, x^d)))), x) for x in w for d in (1, 2, 4)]
        for e, x in draws:
            a[ea[e], va[x]] += 1
            for f, y in draws:
                b[eb[e], eb[f]] += 1
    check(a.sum() == 70*12 and b.sum() == 70*12**2, "Missing calibration event")
    check(np.array_equal(b[np.ix_(eb, eb)], ARITY.T @ ARITY), "Different co-occurrence")
    raw_a, loan_a = borrow(a, 792310001)
    raw_b, loan_b = borrow(b, 792310002)
    left, (right, stars) = from_reveals(raw_a), from_repeats(raw_b)
    dictionary = list(translations(left, right))
    check(len(dictionary) == len(set(dictionary)) == 48, "Missing frame")
    # Hidden physical truth, never passed to from_repeats or the matcher.
    vb = tuple(stars.index(tuple(sorted(eb[e] for e, edge in enumerate(EDGES) if x in edge)))
               for x in range(8))
    rigs, found = [], set()
    for rotation in charts(EDGES):
        actual_b = compose(rotation, vb)
        actual_eb = tuple(eb[EDGES.index(pair)] for pair in push_edges(EDGES, rotation))
        paired = [(ea[e], actual_eb[e]) for e in MATCH]
        first = fits(dictionary, paired[:1])
        exact = fits(first, paired[1:])
        check(len(first) == 4 and len(exact) == 1, "Nonunique registration")
        phi, ep = exact[0]
        check(compose(va, phi) == actual_b and compose(ea, ep) == actual_eb, "Wrong fit")
        found.add(phi)
        rigs.append((actual_b, actual_eb, phi, [p for p, m in first if p != phi]))
    check(len(found) == 48, "Unseen relative pose")
    return left, right, dictionary, (va, ea), rigs, (loan_a, loan_b), stars


def run(write=False):
    a, b, dictionary, (_, ea), rigs, loans, stars = register()
    one, two = Counter(), Counter()
    for _, edges, _, _ in rigs:
        for e in range(12):
            one[len(fits(dictionary, [(ea[e], edges[e])]))] += 1
        for e, f in PAIRS:
            two[len(fits(dictionary, [(ea[e], edges[e]), (ea[f], edges[f])]))] += 1
    check(sum(one.values()) == 48*12 and sum(two.values()) == 48*66, "Alignment count")
    hashes = source_hashes(HOME, [*PINS, "basis.py", "incidence.py"])
    rec = dict(hashes=hashes, seed=SEED, frame_count=len(rigs), left=a, right=b,
               local_stars=stars, loans=loans, one=dict(one), two=dict(two),
               single_draw_events=70*12, two_draw_events=70*12**2, matches=MATCH)
    seal("incidence.json", rec, write)
    print("Alignment", dict(one), dict(two), flush=True)
    return rec
