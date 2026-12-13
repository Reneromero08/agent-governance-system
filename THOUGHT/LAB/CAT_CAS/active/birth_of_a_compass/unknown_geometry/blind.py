"""Choose a single correspondence question without any deployment labels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B relay.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from collections import Counter, defaultdict
from functools import cache
from itertools import combinations, combinations_with_replacement, product

from deeper import shapes, split
from rejections import demand


@cache
def cardinal(n, h):
    if n == 1:
        return 1
    if h == 0:
        return 0
    total = sum(cardinal(k, h-1)*cardinal(n-k, h-1) for k in range(1, (n+1)//2))
    if n % 2 == 0:
        m = cardinal(n//2, h-1)
        total += m*(m+1)//2
    return total


def galleries(n, h):
    """Join smaller shapes. Keep ambiguous galleries, count singleton galleries."""
    if n == 1:
        return []
    groups = {}
    size = 0

    @cache
    def add(word, other):
        return bytes(sorted(word+bytes([other])))

    # A zero separator cannot occur in any nonempty path word.
    for k in range(1, n//2+1):
        a, b = shapes(k, h-1), shapes(n-k, h-1)
        pairs = product(a, b) if k != n-k else combinations_with_replacement(a, 2)
        for (x, xs), (y, ys) in pairs:
            words = [add(w, n-k) for w in xs]+[add(w, k) for w in ys]
            key = b"\x00".join(sorted(words))
            t = "+"+min(x, y)+max(x, y)
            size += 1
            previous = groups.get(key)
            if previous is None:
                groups[key] = t
            elif isinstance(previous, str):
                groups[key] = [previous, t]
            else:
                previous.append(t)
    add.cache_clear()
    demand(size == cardinal(n, h), "Domain mismatch")
    return sorted(tuple(sorted(g)) for g in groups.values() if isinstance(g, list))


def profile(word):
    return (1, 1, *(2*k for k in word))


def possibilities(t):
    """For each ordered pair of profiles, all attainable recipient class sizes."""
    def visit(tree, path):
        if tree == ".":
            return [profile(sorted(path))], {}
        a, b = split(tree)
        u, v = 2*a.count("."), 2*b.count(".")
        xs, left = visit(a, path+(v//2,))
        ys, right = visit(b, path+(u//2,))
        out = defaultdict(set)
        for choices in (left, right):
            for key, values in choices.items():
                out[key].update(values)
        for x in set(xs):
            for y in set(ys):
                out[x, y].add(u)
                out[y, x].add(v)
        return xs+ys, out

    profiles, ranges = visit(t, ())
    return tuple(sorted(profiles)), ranges


def predicates(values, largest):
    if largest:
        yield (largest,)
        return
    # Ignore unattainable sizes. The smallest attainable size votes no.
    pool = sorted(set().union(*values))[1:]
    yield from sorted(s for k in range(1, len(pool)+1) for s in combinations(pool, k))


def question(group, maximum=False, relevant=None):
    """Minimize remaining confusable pairs before learning the actual shape."""
    cards, options = zip(*(possibilities(t) for t in group))
    demand(len(set(cards)) == 1 and all(d.keys() == options[0].keys() for d in options),
           "Ambiguous shapes have different cards")
    pairs = tuple(combinations(range(len(group)), 2)) if relevant is None else tuple(relevant)
    first = len(group)//2
    floor = (0 if relevant is not None else
             len(pairs)-first*(len(group)-first))
    winner, residue = None, pairs
    for src, dst in sorted(options[0]):
        vals = [z[src, dst] for z in options]
        if not any(vals[i].isdisjoint(vals[j]) for i, j in pairs):
            continue
        for yes in predicates(vals, dst[-1] if maximum else None):
            # Bit masks 1, 2, 3 mean no only, yes only, or either.
            replies = tuple(int(not s.issubset(yes))+2*int(not s.isdisjoint(yes)) for s in vals)
            rest = tuple((i, j) for i, j in pairs if replies[i] & replies[j])
            if len(rest) < len(residue):
                winner, residue = (src, dst, yes, replies), rest
                if len(rest) == floor:
                    return winner, residue
    return winner, residue


def design(h):
    modes = (True, False) if h == 6 else (False,)
    counts, catalog = Counter(), []
    for n in range(1, 26):
        for group in galleries(n, h):
            counts[n] += len(group)
            catalog.append((group, tuple(question(group, m) for m in modes)))
    shapes.cache_clear()
    split.cache_clear()
    return catalog, counts


def unresolved(catalog, index=-1):
    return {(group[i], group[j]) for group, methods in catalog
            for i, j in methods[index][1]}
