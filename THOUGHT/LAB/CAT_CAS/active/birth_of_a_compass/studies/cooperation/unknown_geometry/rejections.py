"""Check the rejection certificates recursively, without the search engine.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter
from functools import lru_cache


def demand(ok, message):
    if not ok:
        raise ValueError(message)


# No bit boards. A subtree records its byte string, number of clean
# settings and number that have used the allowed inversion. At a
# terminal family u and v give 2 for clean, 1 for spent and 0 for dead.
@lru_cache(None)
def terminal(copies, u, v):
    if u < v:
        u, v = v, u
    if v and u+v > copies+1:
        return None
    label = 65+6*copies+u*(u+1)//2+v
    return bytes([label]), (u == 2)+(v == 2), (u == 1)+(v == 1)


def read(t):
    copies, index = divmod(t[0]-65, 6)
    demand(0 <= copies <= 4, "Bad leaf")
    return (copies, *((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))[index])


def tight(code):
    copies, u, v = read(code)
    return v > 0 and u+v == copies+1


def combine(a, b):
    if a is None or b is None:
        return None
    x, y = a[0], b[0]
    if len(x) == len(y) == 1 and tight(x) and tight(y):
        return None
    return b"@"+(x+y if x <= y else y+x), a[1]+b[1], a[2]+b[2]


@lru_cache(50000)
def children(t):
    demand(t[0] == 64, "Expected a fork")
    slots = 1
    for j in range(1, len(t)-1):
        slots += 1 if t[j] == 64 else -1
        if not slots:
            return t[1:j+1], t[j+1:]
    raise ValueError("Malformed branch")


@lru_cache(50000)
def unchanged(t, disagree=False):
    if len(t) == 1:
        c, u, v = read(t)
        return terminal(c, max(0, u-disagree), max(0, v-disagree))
    a, b = children(t)
    return combine(unchanged(a, disagree), unchanged(b, disagree))


@lru_cache(4096)
def moves(t):
    """Inductively enumerate all moves up to complement, allowing constants."""
    if len(t) == 1:
        c, u, v = read(t)
        if not c:
            return (), 0
        possible = []
        for alt in (0, 1):
            a = terminal(c-1, u, max(0, v-alt))
            b = terminal(c-1, max(0, u-1), max(0, v+alt-1))
            if a and b:
                possible.append((a, b))
        return tuple(set(possible)), 2
    pairs, raw = set(), 0
    a, b = children(t)
    for focus, sibling in ((a, b), (b, a)):
        options, size = moves(focus)
        raw += size*2
        full, spent = unchanged(sibling), unchanged(sibling, True)
        for x, y in options:
            for u, v in ((full, spent), (spent, full)):
                left, right = combine(x, u), combine(y, v)
                if left and right:
                    pairs.add((left, right) if left <= right else (right, left))
    return tuple(pairs), raw


def initial(shape):
    nodes = []
    for ch in reversed(shape):
        if ch == ".":
            nodes.append(terminal(3, 2, 2))
        else:
            demand(ch == "+" and len(nodes) >= 2, "Bad shape")
            a, b = nodes.pop(), nodes.pop()
            if len(a[0]) == len(b[0]) == 1:
                a = terminal(4, 2, 2)
            nodes.append(combine(a, b))
    demand(len(nodes) == 1, "Disconnected tree")
    return nodes[0][0]


def certify(rows, depths):
    """A lower bound requires universal rejection at the immediately smaller depth."""
    proved = set()
    counts = Counter()

    def blocked(state, depth):
        code, f, s = state
        return f*(depth+1)+s > 1 << depth or (depth, code) in proved

    for depth, key in sorted(rows):
        state = unchanged(key)
        demand(1 <= depth <= 12 and state and state[0] == key and sum(state[1:]) > 1,
               "Illegal rejection record")
        questions, raw = moves(key)
        counts["raw_splits"] += raw
        for a, b in questions:
            if state[1:] in (a[1:], b[1:]):
                # A constant on the live settings can be removed by always
                # taking its honest child and leaving that observer unused.
                counts["constants"] += 1
                continue
            demand(blocked(a, depth-1) or blocked(b, depth-1), "Unrefuted legal question")
            counts["remaining_splits"] += 1
        proved.add((depth, key))
    for shape, optimum in depths.items():
        root = initial(shape)
        demand(blocked(unchanged(root), optimum-1), "Missing root exclusion")
        counts["nonvolume" if 2*shape.count(".")*optimum <= 1 << (optimum-1)
               else "volume"] += 1
    counts["rows"] = len(proved)
    moves.cache_clear()
    unchanged.cache_clear()
    children.cache_clear()
    return counts
