"""Calibrate the held-out panels after sealing the second reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from itertools import combinations
from random import Random

from origin import check, ident, validate
from ledger import span
from panel import Panel
from relearn import basis, rotate


def mixed(rng, lines, extra):
    base = [1 << j for j in range(lines)]
    pool = [r for r in range(1, 1 << lines) if r.bit_count() > 1]
    return base + rng.sample(pool, extra)


def connected(rng):
    # Random recursive tree plus six chords, followed by an invertible change of basis.
    tree = {1 << j | 1 << rng.randrange(j) for j in range(1, 11)}
    edges = [1 << j | 1 << k for j, k in combinations(range(11), 2)]
    return sorted(tree) + rng.sample([e for e in edges if e not in tree], 6)


def panel(i):
    seed = 31870000+i
    rng = Random(seed)
    if i < 24:
        kind, lines, dim = "graph", 11, 6
        data = connected(rng)
    elif i < 72:
        dim = 6 if i < 48 else 7+(i-48)//8
        kind, lines = "mix"+str(dim), 16-dim
        data = mixed(rng, lines, dim)
    elif i < 84:
        kind, lines, dim = "small", 7+i%2, i%6
        data = mixed(rng, lines, dim)
    elif i < 90:
        kind, lines, dim = "repeated", 9, 7
        data = mixed(rng, lines, 2)
        data.extend(rng.choices(data, k=5))
    else:
        kind, lines, dim = "long", 12, 1
        data = mixed(rng, lines, 0)
        data.append((1 << (8+i%5))-1)
    mix = basis(lines, rng)
    rows = [rotate(m, mix) for m in data]
    rng.shuffle(rows)
    check(len(rows)-span(rows) == dim, "Wrong dimension")
    d = Panel(6, seed, 1)
    d.size = lines
    d.wires = [(rng.randrange(16), r) for r in rows]
    obs = d.survey()
    view = dict(lines=obs["lines"], response=obs["response"])
    check(validate(view) == rows, "Calibration drift")
    return view, dict(seed=seed, kind=kind, dim=dim, receipt=d.receipt())


def fresh(old):
    views, cases = zip(*(panel(i) for i in range(96)))
    keys = set(map(ident, views))
    check(len(keys) == 96 and not keys.intersection(map(ident, old)), "Repeated calibration")
    return list(views), list(cases)
