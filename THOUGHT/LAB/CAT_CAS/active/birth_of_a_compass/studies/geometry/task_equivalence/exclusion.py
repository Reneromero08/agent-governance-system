"""Disprove shallow trees in a relaxation that grants unlimited, more flexible instruments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B frontier.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from functools import cache
from itertools import product


def join(a, b):
    return (a, b) if a <= b else (b, a)


def start(hard):
    def make(slots):
        if len(slots) == 1:
            i, = slots
            return 5*(2 if i == 15 else 3+int(i in hard))
        return join(make(slots[::2]), make(slots[1::2]))

    return make(range(16))


# At most four labels in a leaf. Use base five for (clean, spent).
@cache
def spent(s):
    if isinstance(s, int):
        return s//5
    return join(spent(s[0]), spent(s[1]))


@cache
def counts(s):
    if isinstance(s, int):
        return divmod(s, 5)
    x, y = counts(s[0])
    a, b = counts(s[1])
    return x+a, y+b


@cache
def splits(s, divide=False):
    """Return all unordered child pairs. The sibling of each focused half is constant."""
    if isinstance(s, int):
        f, r = counts(s)
        return {join(5*a+b+(f-a), 5*(f-a)+(r-b)+a)
                for a, b in product(range(f+1), range(r+1))
                if not divide or 0 < a+b < f+r}
    out = set()
    for p, q in (s, s[::-1]):
        for a, b in splits(p, divide):
            out.add(join(join(a, q), join(b, spent(q))))
            out.add(join(join(b, q), join(a, spent(q))))
    return out


def cost(s, depth):
    f, r = counts(s)
    return f*(depth+1)+r


@cache
def possible(s, depth, divide=False):
    if sum(counts(s)) <= 1:
        return True
    if cost(s, depth) > 1 << depth:
        return False
    for a, b in sorted(splits(s, divide)):
        if max(cost(a, depth-1), cost(b, depth-1)) <= 1 << (depth-1):
            if possible(a, depth-1) and possible(b, depth-1):
                return True
    return False


def flatten(s):
    return (s,) if isinstance(s, int) else flatten(s[0])+flatten(s[1])


def certificate(roots):
    """Keep only necessary nonvolume failures, including every requested root."""
    rows = set()

    def refute(s, depth, divide):
        if cost(s, depth) > 1 << depth:
            return
        key = depth, divide, bytes(flatten(s)).hex()
        if key in rows:
            return
        if possible(s, depth, divide):
            raise ValueError("Claimed exclusion remains feasible")
        rows.add(key)
        for a, b in sorted(splits(s, divide)):
            if max(cost(a, depth-1), cost(b, depth-1)) > 1 << (depth-1):
                continue
            refute(b if possible(a, depth-1) else a, depth-1, False)

    for hard in roots:
        refute(start(hard), 9, len(hard) == 2)
    return sorted(rows)
