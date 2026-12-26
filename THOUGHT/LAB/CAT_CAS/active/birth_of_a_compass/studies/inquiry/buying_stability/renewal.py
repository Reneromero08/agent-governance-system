"""Integrate all short probe outcomes for every stationary policy and fixed population.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when to request a more reliable test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite control in simulated sign panels
"""
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from math import prod

from audit_trials import EVERY, POS, POPS, WITH, constrain, family, mixed, space
from possibilities import HOME, check, digest, encode, library, read, seal, source_hashes
from trials import WEIGHTS

PIN = "e21a4f1336d4b9a6077e79272a9864e05dd23544f5b2d21d35441a0eeda88346"


@cache
def coins(x, plain):
    table, groups = library()
    physical = [tuple(m.bit_count() for m in table[b]) for b in groups[x]]
    if plain:
        physical = [kind for kind in physical if 4 not in kind]
    results = Counter()
    for t, multiplicity in Counter(physical).items():
        for hits in product((0, 1), repeat=3):
            times = prod(v if h else 8-v for v, h in zip(t, hits))
            if times:
                # A seven-command reading exposes the type exactly.
                protected = tuple(0 if v == 0 else 1 if v == 2 else 2 for v in t)
                results[hits, protected] += multiplicity*times
    return results


def distribution(r, policy, actions, x, plain, paths):
    values = Counter()
    for (hits, protected), times in coins(x, plain).items():
        state = [0, 0, 0]
        face, price = 255, 0
        while True:
            a = policy[actions[tuple(state)]]
            if a == 6:
                break
            i, big = divmod(a, 2)
            check((not state[i] or (big and state[i] < 3)) and a in range(6), "Illegal tree")
            state[i] = 3+protected[i] if big else 1+hits[i]
            face = constrain(face, i, big, ((0, 2, 4)[protected[i]] if big else hits[i]))
            price += 14 if big else 1
        s = r & family(face)
        check(price and s and face >> x & 1, "Impossible transition")
        if mixed(s):
            implied = {r & h for k, h in enumerate(WITH) if face >> k & 1 and r & h}
            if len(implied) > 1:
                paths.add((r, tuple(state), face, s))
        values[s, price] += times
    return [(s, c, Fraction(k, values.total())) for (s, c), k in values.items()]


def evaluate(record, actions, plain, name):
    plans = {int(r): bytes.fromhex(v) for r, v in record["selected"].items()}
    check(set(plans) == space()[0], "Unexpected reached family")
    kernels = {}
    paths = set()
    for r, plan in plans.items():
        for x in range(8):
            if r & WITH[x]:
                kernels[r, x] = distribution(r, plan, actions, x, plain, paths)
    # Ignore all query locations and count only the number of short
    # failures. Reweighting the four profiles covers every hidden
    # permutation of transfer frequencies.
    totals = []
    minimum = Fraction(1)
    for j, pop in enumerate(POPS):
        for weights in (WEIGHTS if plain else [(1, 1, 1, 1)]):
            current = {}
            for r in sorted((q for q in plans if q >> j & 1), key=int.bit_count):
                cost = stay = Fraction(0)
                for x, count in zip(sorted(pop), weights):
                    for s, c, p in kernels[r, x]:
                        mass = p*count
                        if s == r:
                            stay += mass
                        cost += mass*(c+(current[s] if s != r and mixed(s) else 0))
                denom = sum(weights)-stay
                check(denom > 0, "Stationary stall")
                minimum = min(minimum, denom/sum(weights))
                current[r] = cost/denom
            if not plain:
                check(abs(float(current[EVERY])-record["costs"][j]) < 1e-8, "Accounting differs")
            totals.append(current[EVERY])
    check(all(s == r for r, _, _, s in paths), "Found an informative partial departure")
    if name in ("finish", "resolve"):
        check(not paths, "Unresolved exact transition")
    avg = sum(totals)/len(totals)
    return dict(families=len(plans), mean=float(avg), mean_fraction=str(avg), fixed_laws=len(totals),
                partial_exits=len(paths), minimum_progress=str(minimum),
                max_price=float(max(totals)), min_price=float(min(totals)))


def report(write=False):
    check(digest("deadline.json") == PIN, "Changed comparison")
    data = read("policies.json")
    actions = {tuple(k): i for i, k in enumerate(data["keys"])}
    values = {law: {name: evaluate(record, actions, law == "shifted", name)
                    for name, record in data["tables"].items()} for law in ("balanced", "shifted")}
    hashes = source_hashes(HOME, ["renewal.py", "deadline.json"])
    seal("renewal.json", encode(dict(hashes=hashes, costs=values)), write)
    print("Uncapped price", {k: round(v["adaptive"]["mean"], 5) for k, v in values.items()})
    return values
