"""Extract a binary operation from the symmetries of a family of maps.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock
"""
from itertools import combinations, permutations


def inverse(f):
    return tuple(f.index(j) for j in range(len(f)))


def compose(g, f):
    return tuple(g[x] for x in f)


def midpoint(symmetries):
    if not symmetries:
        return None
    names = range(len(symmetries[0]))
    table = [[None]*len(names) for _ in names]
    for i in names:
        table[i][i] = i
    for i, j in combinations(names, 2):
        fixed = set(names)
        for g in symmetries:
            if {g[i], g[j]} == {i, j}:
                fixed.intersection_update(x for x in names if g[x] == x)
        if len(fixed) != 1:
            return None
        table[i][j] = table[j][i] = fixed.pop()
    return table


def compatible(m, n, f):
    return all(f[point] == n[f[i]][f[j]] for i, row in enumerate(m)
               for j, point in enumerate(row))


def extract(family):
    if isinstance(family, str) or not family:
        return None
    back = inverse(family[0])
    first = midpoint([compose(back, f) for f in family])
    second = midpoint([compose(f, back) for f in family])
    if first is None or second is None:
        return None
    if not all(compatible(first, second, f) for f in family):
        return None
    return [first, second]


def operations(states):
    results = {k: extract(states[k]) for k in (2, 3)}
    valid = [k for k in results if results[k] is not None]
    if not valid or any(results[k] != results[valid[0]] for k in valid):
        return dict(order=None, tables=None)
    return dict(order=valid[0], tables=results[valid[0]])


def solve(table, x, value):
    row = table[x]
    if row.count(value) != 1:
        raise ValueError("No unique extension")
    return row.index(value)


def generate(table, a, b):
    if a == b:
        raise ValueError("Two different anchors required")
    seq = [a, b]
    for _ in range(len(table)):
        seq.append(solve(table, seq[-2], seq[-1]))
    if seq[-2:] != seq[:2] or len(set(seq[:-2])) != len(table):
        raise ValueError("Did not close after visiting every site")
    return tuple(seq[:-2])


def addition(table, origin):
    return [[solve(table, origin, x) for x in row] for row in table]


def dictionary(source, target, first, second):
    (x, u), (y, v) = first, second
    a, b = generate(source, x, y), generate(target, u, v)
    return compose(b, inverse(a))


def vocabulary(source, target):
    # All images of a reference pair. No order of the names is assumed.
    return {dictionary(source, target, (0, i), (1, j))
            for i, j in permutations(range(len(target)), 2)}
