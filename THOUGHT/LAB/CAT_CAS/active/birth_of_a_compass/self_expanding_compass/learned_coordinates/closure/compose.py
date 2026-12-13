"""Recombine verified parent leaves under the same distinct-rank allowance.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to complete a diagnostic from its own incomplete results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from origin import BUDGET, WIDTH, bits, check, ident
from views import Exhausted, Survey, rotations


def address(x, y, i, n):
    j = (i+1) % n
    return ((x >> i & 1) + 2*(y >> i & 1) + 4*(x >> j & 1) + 8*(y >> j & 1))


def combine(program, x, y, n):
    return sum(((program >> address(x, y, i, n)) & 1) << i for i in range(n))


def minimal(family):
    out = []
    for x in sorted(family, key=lambda u: (u.bit_count(), u)):
        if not any(x & y == y for y in out):
            out.append(x)
    return out


def finish(rows, dim, leaves, program):
    """Only a full distinct census can release a word. One pass per new seed."""
    s = Survey(rows, 0)
    target = (1 << dim)-1
    generated = set()
    calls = checks = 0
    for seed in leaves:
        if seed in generated:
            continue
        products = []
        if program is not None:
            for x in sorted(generated):
                products.append(combine(program, x, seed, len(rows)))
                calls += 1
        for word in [seed, *products]:
            if not word:
                continue
            checks += 1
            check(0 < word <= s.full and s.stable(word), "Invalid derived word")
            generated.add(word)
        check(len(generated) <= target, "Broken nullity bound")
        if len(generated) == target:
            break
    done = len(generated) == target
    family = minimal(generated) if done else []
    words = [list(bits(m)) for m in family if m.bit_count() <= WIDTH]
    status = ("witness" if words else "absent") if done else "unknown"
    return dict(complete=done, status=status, family=family, words=words, dim=dim,
                calls=calls, checks=checks, count=len(generated),
                census=ident(sorted(generated)), seeds=len(leaves), seed_hash=ident(leaves))


def collect(s, pattern):
    """Use the parent's rotations. Each descent reserves one missing coordinate."""
    masks = rotations(pattern)
    history = []

    def view(q):
        u, d = s.view(q)
        history.append([q, u, d])
        return u, d

    def descend(u, d, preserve=0):
        for mask in masks:
            child = u & mask
            drop = u ^ child
            if not drop or drop & preserve:
                continue
            check(drop.bit_count() == 1, "Uncertified restriction")
            smaller, subdim = view(child)
            check(subdim+1 == d, "Child not a proper restriction")
            if preserve & smaller == preserve:
                return smaller, subdim, drop
        raise Exhausted

    root, dim = view(s.full)
    found = []
    try:
        todo = []
        u, d = root, dim
        while d > 1:
            old = u, d
            u, d, drop = descend(u, d)
            todo.append((*old, drop))
        if d:
            found.append(u)
        for u, d, keep in reversed(todo):
            while d > 1:
                u, d, _ = descend(u, d, keep)
            check(u & keep, "Obligation lost")
            found.append(u)
    except Exhausted:
        pass
    return dim, found, history


def active(rows, pattern, program, budget=BUDGET):
    s = Survey(rows, budget)
    dim, leaves, history = collect(s, pattern)
    a = finish(rows, dim, leaves, program)
    return dict(a, ranks=len(s.ranks), queries=len(s.memo), trace=ident(history))


def direct(rows, raw, dim, program):
    # No hidden second pass. 'dim' uses the full-set rank already requested
    # by the old reader. Only attempt a repair on withheld raw results.
    if raw["complete"]:
        return dict(complete=True, family=raw["family"], status=raw["status"],
                    words=raw["words"], ranks=raw["ranks"], checks=0, calls=0)
    return dict(finish(rows, dim, raw["family"], program), ranks=raw["ranks"])
