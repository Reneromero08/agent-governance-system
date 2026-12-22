"""Construct independent binary ambiguities by complete solo calibration.

FRAME: readout
OFF-FRAME: simulated sample exchange with real quantized image operations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_interlock.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, causal order of discoveries in coupled processes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from itertools import combinations, product
from random import Random
from hashlib import sha256

from PIL import ImageOps
from reagent_bench import OPS, coordinates, catalog

START = frozenset((64, 192))
WORLDS = tuple(product(range(2), repeat=3))
SEEDS = {'cross4':47001, 'feedback5':47002}


def exclude():
    # Keep fingerprints of both previous catalogs. Identical bytes cannot
    # survive this filter. No earlier responses or choices enter planning.
    return {sha256(row).digest() for k in ('cascade', 'parallel') for row in catalog(k)[0]}


def manufacture(name, old):
    a, b = coordinates()
    tables = {}
    for i, j, k in product(range(12), repeat=3):
        p = OPS[i](a, b)
        if name == 'cross4':
            q, bits = OPS[j](b, a), 4
        else:
            assert name == 'feedback5'
            q, bits = OPS[j](p, a), 5
        raw = ImageOps.posterize(OPS[k](p, q), bits).tobytes()
        if sha256(raw).digest() not in old:
            tables.setdefault(raw, (i, j, k))
    return list(tables), list(tables.values())


def saturate(tables, initial, hide=None):
    stock = set(initial)
    while True:
        keys = [256*x+y for x in stock for y in stock]
        new = {f[q] for i, f in enumerate(tables) for q in keys
               if not hide or hide[0] != i or f[q] == hide[1][q]}
        if new <= stock:
            return frozenset(stock)
        stock.update(new)


def manifest(name, tables):
    classes = {}
    stocks = []
    for i, table in enumerate(tables):
        solo = sorted(saturate([table], START))
        stocks.append(frozenset(solo))
        signature = (tuple(solo), bytes(table[256*x+y] for x in solo for y in solo))
        classes.setdefault(signature, []).append(i)
    ambiguous = [v for v in classes.values() if len(v)>1]
    assert len(ambiguous) >= 3
    rng = Random(SEEDS[name])
    selected, seen = [], set()
    banks = [list(combinations(v, 2)) for v in ambiguous]
    for _ in range(16384):
        trio = tuple(rng.choice(banks[j]) for j in rng.sample(range(len(banks)), 3))
        key = tuple(sorted(trio))
        if key not in seen:
            selected.append(trio)
            seen.add(key)
        if len(selected) == 256:
            break
    assert selected
    return stocks, ambiguous, selected


def bench(tables, stocks, trio):
    assert all(stocks[a] == stocks[b] for a, b in trio)
    return (tuple((tables[a], tables[b]) for a, b in trio),
            frozenset().union(*(stocks[a] for a, b in trio)))
