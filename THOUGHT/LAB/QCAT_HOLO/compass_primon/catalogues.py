"""Public descriptions of experiments. No source keys, measurements or hidden row."""

from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random


HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
BANK = LAB / "CAT_CAS/active/birth_of_a_compass/knowability_engine/conductor/bank.py"
if sha256(BANK.read_bytes()).hexdigest() != "4665c38f95a42832799c6edded43039749f2f4eb39b083eb27f6d001014568ae":
    raise ValueError("Primon source changed")
spec = spec_from_file_location("primon", BANK)
bank = module_from_spec(spec)
spec.loader.exec_module(bank)


def spin(diagonal, rng):
    # Bloch coordinates in half units. A pooled setting chooses one signed axis fairly.
    axes = [tuple(s if k == j else 0 for k in range(3))
            for j in range(3) for s in (1, -1)]
    states = [(0, 0, 0)] + [tuple(2*x for x in a) for a in axes]
    states += list(product((-1, 1), repeat=3)) if diagonal else axes
    options = [(j, k, sign) for j, k in combinations(range(3), 2) for sign in (1, -1)]
    settings = [(j, j, 1) for j in range(3)] + rng.sample(options, 3)
    rng.shuffle(states)
    rng.shuffle(settings)
    rows = [[v[j] + sign*v[k] for j, k, sign in settings] for v in states]
    hints = [[int(j == k) for j, k, _ in settings] for _ in states]
    return states, settings, rows, [int(2 in map(abs, v)) for v in states], hints


def prime(quarter, rng):
    fields = rng.sample([d for d in range(43, 240, 4) if bank.prime(d)], 6)
    settings = rng.sample([p for p in range(3, 32, 2) if bank.prime(p)], 6)
    pairs = permutations(fields, 2) if quarter else combinations(fields, 2)
    states = [(d, d, 4) for d in fields] + [(d, e, 1 if quarter else 2) for d, e in pairs]
    rng.shuffle(states)
    components = {d: [bank.total(d, p) for p in settings] for d in fields}
    rows = [[w*x + (4-w)*y for x, y in zip(components[d], components[e])]
            for d, e, w in states]
    hints = [[int(x not in (0, 8)) for x in row] for row in rows]
    return states, settings, rows, [int(d != e) for d, e, w in states], hints


def storage(rack, rng):
    order = rng.sample(range(6), 6)
    if rack:
        pairs = list(combinations(order[:3], 2)) + list(combinations(order[3:], 2))
    else:
        pairs = [(order[j-1], order[j]) for j in range(6)]
    states = [()] + [(i,) for i in range(6)] + pairs
    rng.shuffle(states)
    settings = rng.sample(range(6), 6)
    rows = [[int(j not in lost) for j in settings] for lost in states]
    hints = [[int(len(lost) == 2 and j in lost) for j in settings] for lost in states]
    return states, settings, rows, [int(len(lost) < 2) for lost in states], hints


def build(panel, seed):
    domain, family, _ = panel.split("-")
    rng = Random(f"{seed}/{panel}")
    factory = {"spin": spin, "prime": prime, "storage": storage}[domain]
    for _ in range(3):
        states, settings, rows, actions, hints = factory(family in ("diagonal", "quarter", "rack"), rng)
        # The generic policy receives only anonymous integers. Randomize the two action names.
        flip = rng.randrange(2)
        public = dict(rows=rows, actions=[x ^ flip for x in actions], prices=[1]*6, budget=6)
        yield dict(public=public, hints=hints, settings=settings, states=states, flip=flip)
