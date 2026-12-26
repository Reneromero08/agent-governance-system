"""Play exact-frequency comparisons on nested partitions of octets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 seek a cheaper calibration using arbitrary pairs of the original observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from functools import lru_cache
from itertools import combinations


# A leaf represents a named pair A_i,B_i or a free family. A marked leaf
# here is a pin for a placement query, independent of the diagonal checks.
PAIR, FREE, PIN = (0,), (1,), (2,)
SPLIT = 3
memo = lru_cache(maxsize=100_000)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fork(left, right):
    """A component knows which names are on opposite sides, up to reversal."""
    a, b = sorted((tuple(sorted(left)), tuple(sorted(right))))
    return SPLIT, a, b


@memo
def counts(forest):
    pairs, free, pins = 0, 0, 0
    for part in forest:
        if part[0] == SPLIT:
            for side in part[1:]:
                a, b, c = counts(side)
                pairs += a
                free += b
                pins += c
        elif part == FREE:
            free += 1
        else:
            pairs += 1
            pins += int(part == PIN)
    return pairs, free, pins


@memo
def fits(m, forest, reserve=0):
    """Can we put all pins in octet zero and respect every imposed split?

    Each octet reserves two pair slots and four individual free slots.
    Unconstrained singletons fit in the remaining slots by total capacity.
    Only pinned singletons need to propagate to the left child.
    """
    n, f, _ = counts(forest)
    singles = reserve + forest.count(PIN)
    if n+reserve > 2*m or f > 4*m or singles > 2:
        return False
    parts = tuple(z for z in forest if z[0] == SPLIT)
    if not parts:
        return True
    require(m > 1, "Constraint below octet")

    def orient(i, left, right):
        if i == len(parts):
            return (fits(m//2, tuple(sorted(left)), singles) and
                    fits(m//2, tuple(sorted(right)), 0))
        _, a, b = parts[i]
        if not counts(b)[2] and orient(i+1, left+a, right+b):
            return True
        return a != b and not counts(a)[2] and orient(i+1, left+b, right+a)
    return orient(0, (), ())


@memo
def pin(forest, i, j):
    """Indices count pair leaves in traversal order. Free names do not count."""
    out = []
    for part in forest:
        k = counts((part,))[0]
        if 0 <= i < k or 0 <= j < k:
            if part == PAIR:
                out.append(PIN)
            else:
                _, a, b = part
                l = counts(a)[0]
                out.append(fork(pin(a, i, j), pin(b, i-l, j-l)))
        else:
            out.append(part)
        i -= k
        j -= k
    return tuple(sorted(out))


def neighbors(m, forest):
    """An edge admits an ordinary two-pair octet with both endpoints."""
    n = counts(forest)[0]
    r = m+3
    edges = [0]*r
    for i, j in combinations(range(r), 2):
        # Untouched indices are unrestricted singletons.
        if fits(m, pin(forest, min(i, n), min(j, n)), int(i >= n)+int(j >= n)):
            edges[i] |= 1 << j
            edges[j] |= 1 << i
    return tuple(edges)


def paths(forest):
    """Every endpoint, including every occurrence of repeated shapes."""
    for k, part in enumerate(forest):
        if part[0] != SPLIT:
            yield (k,)
        else:
            for j in (1, 2):
                for sub in paths(part[j]):
                    yield (k, j)+sub


def expose(part, path):
    if len(path) == 1:
        return (part,), (), (0,)
    return part[path[1]], part[3-path[1]], path[2:]


def answers(forest, p, q, height):
    """Possible updates, largest distance first. Never reply within an octet."""
    if not height:
        return
    i, j = p[0], q[0]
    rest = tuple(z for k, z in enumerate(forest) if k not in (i, j))

    def replace(left, right):
        return tuple(sorted(rest+(fork(left, right),)))

    if i == j:
        if p[1] != q[1]:
            yield forest  # already forced apart at this split
            return
        a, b, t = expose(forest[i], p)
        for inner in answers(a, t, q[2:], height-1):
            yield replace(inner, b)
    else:
        a, b, t = expose(forest[i], p)
        c, d, u = expose(forest[j], q)
        yield replace(a+d, b+c)
        # Same side, then reveal a lower split. Keep order until both
        # endpoints have been located, only then canonicalize the union.
        u = (u[0]+len(a),)+u[1:]
        for inner in answers(a+c, t, u, height-1):
            yield replace(inner, b+d)


def moves(m, forest):
    """New comparisons up to identical lists of successor shapes."""
    seen = set()
    old = tuple(paths(forest))
    k = len(forest)
    for extra in ((), (PAIR,), (FREE,), (PAIR, PAIR), (FREE, FREE), (PAIR, FREE)):
        full = forest+extra
        n, f, _ = counts(full)
        if n > m+3 or f > 8*m-2*(m+3):
            continue
        if len(extra) == 2:
            queries = [((k,), (k+1,))]
        elif extra:
            queries = ((p, (k,)) for p in old)
        else:
            queries = combinations(old, 2)
        for p, q in queries:
            options = tuple(answers(full, p, q, m.bit_length()-1))
            require(options, ("Forced same octet before last question", forest, p, q))
            if forest not in options and options not in seen:
                seen.add(options)
                yield options


def four(forest):
    """Keep a four-leaf star from being vulnerable to a fifth question."""
    return any(part[0] == SPLIT and len(part[i]) == 1 and part[i][0] in (PAIR, FREE)
               and counts(part[3-i]) == (4, 0, 0)
               for part in forest for i in (1, 2))


def reply(m, options):
    first = options[0]
    if fits(m, first) and not (m == 4 and four(first)):
        return 0
    require(len(options) >= 2 and fits(m, options[1]), ("No second choice", options))
    return 1
