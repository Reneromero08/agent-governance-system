"""Score sealed families independently in the evaluator's physical coordinates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify what remains observable when the reference moves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact pulse model on shifted primitive sums
OFF-FRAME: calibration study of information retained by shifted instruments
"""
from collections import Counter
from itertools import permutations
from math import gcd, prod

import lab
from lab import require


def lift(period, size, unit):
    """Vary one prime-power chart and fix every other maximal chart."""
    other = period//size
    return 1+other*((unit-1)*pow(other, -1, size) % size)


def transform(device, laws, shifts, unit):
    period, z = device.period, device.origin
    require(gcd(unit, period) == 1, "Not invertible")
    changed = tuple((z+unit*(x-z)) % period for x in shifts)
    new_laws = tuple(tuple(unit*v % len(law) for v in law) for law in laws)
    a, b, _ = device.row
    for old, new in zip(shifts, changed, strict=True):
        require((b+new*a-unit*(b+old*a)) % period == 0, "Base residue drift")
    for law, new in zip(laws, new_laws, strict=True):
        require(len(set(new)) == len(new) and
                all((v*unit-u) % len(law) == 0 for v, u in zip(law, new, strict=True)),
                "Changed labels are not a unit scaling")
    return changed, new_laws


def audit(session, report):
    device = session.device
    widths = device.live.widths
    p_map = lab.pop.powers(widths)
    physical = {p: tuple(sorted(m for m, q in p_map.items() if p == q)) for p in set(p_map.values())}
    groups = lab.observer.chains(device.model, device.zero)
    require(len(report.axes) == len(groups) == len(physical), "Missing physical axis")
    r, d = session.shifts
    z = device.origin
    witnesses = []
    for group, axis in zip(groups, report.axes, strict=True):
        chain = physical.pop(p_map[widths[group[-1]]])
        require(chain == tuple(widths[i] for i in group), "Wrong orientation")
        maximum = chain[-1]
        pairs = {}
        for u in range(1, maximum):
            if gcd(u, maximum) != 1:
                continue
            pair = tuple(sum((z+u*(x-z)) % m == 0 for m in chain) for x in (r, d))
            pairs.setdefault(pair, u)
        require(set(axis.joint) == set(pairs), "Missing or extra possibility")
        require(axis.relative == sum((d-r) % m == 0 for m in chain), "Relative chain drift")
        witnesses.append((maximum, pairs))
    require(not physical, "Unexamined physical group")
    # The same multiplier must realize all desired levels, including at
    # every mixed width. Make witnesses for both extrema of each marginal.
    for side, bounds in enumerate(report.bounds):
        for extreme, forecast in zip((min, max), bounds, strict=True):
            unit = 1
            for maximum, pairs in witnesses:
                pair = extreme(pairs, key=lambda t: t[side])
                unit = unit*lift(device.period, maximum, pairs[pair]) % device.period
            value = (z+unit*(session.shifts[side]-z)) % device.period
            require(device.live.measure(value) == forecast, "Impossible claimed extremum")
    expected = [prod(len({t[j] for t in pairs}) for _, pairs in witnesses) for j in (0, 1)]
    expected.append(prod(len(pairs) for _, pairs in witnesses))
    require(tuple(expected) == report.sizes, "Inconsistent family size")
    return len(witnesses)


def word_test():
    """Choose the first tray as coordinates. A single hit fixes the other target.

    For each suffix a hit has a unique last command in both trays.
    Checking those positive words therefore checks all negative words too.
    """
    tests = []
    witness = None
    for m in range(2, 8):
        counts = Counter()
        for f in permutations(range(m)):
            linear = all(f[i] == f[1]*i % m for i in range(m))
            for q in range(m):
                counts["single"] += 1
                pairs = all((f[i]+f[(q-i) % m]) % m == f[q] for i in range(m))
                if not pairs:
                    require(not linear, "Lost a true symmetry")
                    continue
                counts["pair"] += 1
                fail = next(((i, j, (q-i-j) % m) for i in range(m) for j in range(m)
                             if (f[i]+f[j]+f[(q-i-j) % m]) % m != f[q]), None)
                if fail is not None and witness is None:
                    witness = dict(size=m, permutation=f, target=q, new_target=f[q], triple=fail)
                require((fail is None) == linear, "Triples and unit maps disagree")
                counts["triple"] += fail is None
        tests.append(dict(size=m, **counts))
    return dict(counts=tests, separating_word=witness)
