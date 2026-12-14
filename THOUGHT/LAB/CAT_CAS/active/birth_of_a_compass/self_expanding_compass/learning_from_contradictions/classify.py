"""Check every returned kernel and classify under changes of coordinates.

FRAME: calibration
CONSTRUCTION INPUTS: generated bases, rank and slot operations
VERIFICATION INPUTS: independent minimal dependence predicate, seven-space test
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate register maps from parity obstructions on C-Wall 3
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite five-call binary linear shifts and arbitrary binary readouts
"""
from collections import Counter, deque
from functools import lru_cache

from cycles import moves, require
from generator import quotient
from witness import apply, sums


def forbidden(w):
    a, b, c, d = (w >> i & 15 for i in (0, 4, 8, 12))
    vals = [v for v in [a, b, c, d, a ^ b ^ c ^ d] if v]
    return bool(vals) and len(sums(vals)) == 2 ** (len(vals)-1)


def canonical(basis):
    rows = []
    for x in basis:
        for y in rows:
            x = min(x, x ^ y)
        require(x != 0, "dependent basis")
        rows = [min(y, x ^ y) for y in rows] + [x]
        rows.sort(reverse=True)
    return tuple(rows)


@lru_cache(None)
def changed(x):
    return tuple(moves(x))


def orbit(first):
    root = canonical(first)
    seen = {root}
    q = deque([root])
    while q:
        for bs in zip(*map(changed, q.popleft())):
            k = canonical(bs)
            if k not in seen:
                seen.add(k)
                q.append(k)
    return seen


def classify(all_bases, mask):
    require({w for w in range(65536) if forbidden(w)} == mask, "different rank test")
    seen = orbit(all_bases[0])
    projection_profiles = Counter()
    for bs in seen:
        dims = []
        for i in range(5):
            def column(x):
                if i:
                    return x >> (4*(i-1)) & 15
                return (x ^ (x >> 4) ^ (x >> 8) ^ (x >> 12)) & 15
            dims.append(len(sums(map(column, bs))).bit_length()-1)
        projection_profiles[tuple(sorted(dims))] += 1
    tested = 0
    for bs in all_bases:
        require(canonical(bs) in seen, "second orbit requires its own solver")
        space = sums(bs)
        require(len(space) == 64 and not space & mask, "bad six-space")
        cols = quotient(space)
        require(len(sums(cols)) == 1024 and all(apply(cols, x) == 0 for x in space),
                "kernel mismatch")
        # A seventh direction would be a nonzero output coset containing
        # no forbidden word. Generate every one from free columns.
        reps = sums([1 << i for i, x in enumerate(cols) if
                     x and x & (x-1) == 0 and cols.index(x) == i])
        require(len(reps) == 1024 and len({apply(cols, x) for x in reps}) == 1024,
                "missing coset")
        for x in reps - {0}:
            tested += 1
            require(any((y ^ x) in mask for y in space), "surviving seven-space")
    return dict(orbit=len(seen), charts=len(all_bases),
                unique_charts=len(set(map(canonical, all_bases))),
                profiles=[[list(k), v] for k, v in projection_profiles.items()],
                cosets=tested, seven_spaces=0)
