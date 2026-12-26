"""Public decisions. No equation, calibration set, row index or key is available.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check --table /path/to/s16.txt
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test selective refinement of local measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact arithmetic on a known prime panel
OFF-FRAME: resolves a value for calibration
"""
from functools import lru_cache

NAMES = ("selective", "uniform", "ascending", "descending", "shuffled", "only_two")


def selective(slots):
    """Counts are public. Resolve every saturated axis on two terms."""
    skip = max(range(3), key=lambda i: len(slots[i]))
    return tuple((p, i) for i in range(3) if i != skip for p in slots[i])


def prefix(slots, order):
    left = list(map(len, slots))
    live = sum(n > 0 for n in left)
    paid = []
    for p, i in order:
        if live <= 1:
            break
        paid.append((p, i))
        left[i] -= 1
        live -= left[i] == 0
    return tuple(paid)


@lru_cache(maxsize=16384)
def deterministic(slots):
    whole = tuple(sorted((p, i) for i in range(3) for p in slots[i]))
    fav = whole[:1] if whole and whole[0][0] == 2 else ()
    return (selective(slots), whole, prefix(slots, whole), prefix(slots, reversed(whole)),
            prefix(slots, fav))


def plans(slots, rng):
    best, full, asc, desc, two = deterministic(slots)
    order = list(full)
    rng.shuffle(order)
    return best, full, asc, desc, prefix(slots, order), two


def decode(base, slots, k, plan, read, check=None):
    """Return (sum or None, alarm). Exponents must be at least k."""
    terms = list(base)
    left = list(map(len, slots))
    for p, i in plan:
        value = read(p)
        if value < k or (check is not None and check(p) != value):
            return None, True
        terms[i] *= p**(value-k)
        left[i] -= 1
    a, b, c = terms
    if left[0]:
        if left[1] or left[2]:
            return None, False
        a = c-b
    elif left[1]:
        if left[2]:
            return None, False
        b = c-a
    elif left[2]:
        c = a+b
    if not (0 < a <= b and a+b == c):
        return None, True
    return (a, b, c), False
