"""Check disproof rows directly by distance shells and verify the positive trees.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B frontier.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from collections import Counter
from functools import cache
from itertools import combinations, product
from math import gcd

from route_audit import check


@cache
def canon(row):
    """Independent normal form on 16 leaves in depth-first order."""
    if len(row) == 1:
        return row
    mid = len(row)//2
    a, b = sorted((canon(row[:mid]), canon(row[mid:])))
    return a+b


def exclusions(rows):
    rejected, demand = set(), set()
    counts = Counter()
    for d, divide, word in rows:
        row = bytes.fromhex(word)
        labels = list(map(lambda z: divmod(z, 5), row))
        check(len(row) == 16 and all(a+b <= 4 for a, b in labels)
              and sum(a+b for a, b in labels) > 1, "Invalid disproof state")
        check(0 < d <= 9 and (not divide or d == 9), "Invalid disproof depth")
        if d == 9:
            demand.add((canon(row), divide))

        def loses(u):
            if sum(z//5*d+z % 5 for z in u) > 1 << (d-1):
                return True
            return (d-1, canon(u)) in rejected

        for p, (f, s) in enumerate(labels):
            for flags in range(16):
                # All four exterior shells, including complementary questions.
                side = [int(i != p and bool(flags & (1 << ((p ^ i).bit_length()-1))))
                        for i in range(16)]
                low = bytearray(a if b else z for (a, _), b, z in zip(labels, side, row))
                high = bytearray(z if b else a for (a, _), b, z in zip(labels, side, row))
                for x, y in product(range(f+1), range(s+1)):
                    if divide and x+y in (0, f+s):
                        continue
                    low[p] = (f-x)*5+(s-y)+x
                    high[p] = 5*x+y+(f-x)
                    check(loses(bytes(low)) or loses(bytes(high)), "Unrefuted question")
                    counts["questions"] += 1
        if not divide:
            rejected.add((d, canon(row)))
        counts["rows"] += 1

    # Index by reversing four bits to turn low-bit groups into consecutive leaves.
    order = [int(f"{i:04b}"[::-1], 2) for i in range(16)]
    required = set()
    for h in (2, 3):
        for hard in combinations(range(15), h):
            if h == 2 and any(i % 2 == 0 for i in hard) and all(i % 4 != 3 for i in hard):
                continue
            raw = bytes(10 if i == 15 else 20 if i in hard else 15 for i in order)
            required.add((canon(raw), h == 2))
            counts["placements_"+str(h)] += 1
    check(demand == required, "Missing or extra root")
    canon.cache_clear()
    return counts



def witnesses(trees):
    """Vary the merged pair independently at every quartet. Exterior bits are fixed."""
    from nine import normalize
    from quotient import classes, translate

    counts, required = Counter(), set()
    for h in range(3):
        for hard in combinations(range(15), h):
            if h == 2 and (all(i % 2 for i in hard) or any(i % 4 == 3 for i in hard)):
                continue
            shape, order = normalize(hard)
            check(sorted(order) == list(range(16)) and order[15] == 15, "Bad alignment")
            check({order[i] for i in shape} == set(hard), "Bad placement")
            check(all(gcd(16, i-j) == gcd(16, order[i]-order[j])
                      for i, j in combinations(range(16), 2)), "Changed exterior level")
            required.add(shape)
            counts["placements_"+str(h)] += 1
    check(required == set(trees), "Missing witness")

    for hard, tree in trees.items():
        maps = {}
        for i in range(16):
            slots = (0, 2) if i == 15 else range(4)
            labels = set()
            maps[i] = []
            for pair in [()] if i in hard or i == 15 else combinations(slots, 2):
                m = classes(i, pair, hard)
                check(set(m) == set(slots), "Lost a slot")
                ties = [e for e in combinations(slots, 2) if m[e[0]] == m[e[1]]]
                check(ties == ([pair] if pair else []), "Invalid decision classes")
                labels.update(m.values())
                maps[i].append(m)
            check(len(labels) == len(slots)-int(len(maps[i]) > 1), "Inconsistent label set")
        check(len({v for variants in maps.values() for m in variants for v in m.values()})
              == 47+len(hard), "Repeated label across blocks")

        def inspect(node, history):
            check(len(history) <= 9, "More than nine replies")
            counts["prefixes"] += 1
            if isinstance(node, int):
                return
            p, c, lo, hi = node
            check(p in range(31) and history.count(p) < 3+int(p in hard), "Overdrawn family")
            for m in maps[p % 16]:
                mask = translate(p, c, m, hard)
                check(0 < mask < 127 and mask & 15 == c & 15, "Changed an exterior reply")
            inspect(lo, history+(p,))
            inspect(hi, history+(p,))

        inspect(tree, ())
        for i, choices in maps.items():
            for m in choices:
                for slot, label in m.items():
                    x = i+16*slot
                    for flip in range(-1, 9):
                        node, d = tree, 0
                        while not isinstance(node, int):
                            p, c, lo, hi = node
                            mask = translate(p, c, m, hard) if p % 16 == i else c
                            b = bool(mask & gcd(64, x-p)) ^ (flip == d)
                            node = hi if b else lo
                            d += 1
                        check(node == label, "Wrong decision class")
                        counts["runs"] += 1
        counts["trees"] += 1
    return counts


def overlaps(g, chart):
    """GEOM-01. Use the letter partitions to calculate projector inner products."""
    from fractions import Fraction
    columns = list(zip(*g.symbols))

    @cache
    def inner(p, q):
        a, b = columns[p], columns[q]
        left, right = Counter(a), Counter(b)
        joint = Counter(zip(a, b))
        return sum(Fraction(n*n, left[x]*right[y]) for (x, y), n in joint.items())

    blocks = [tuple(chart.columns[p] for p in (i, i+16)) for i in range(15)]
    anchor = chart.columns[15]
    six = {frozenset((p, q)) for p, q in combinations(range(31), 2) if inner(p, q) == 6}
    check(six == set(map(frozenset, blocks)), "Wrong pairs at score six")
    scores = {}
    for i, block in enumerate(blocks):
        values = {inner(p, anchor) for p in block}
        check(len(values) == 1, "Dependent on representative")
        value, = values
        check(value == 1+gcd(16, i-15).bit_length(), "Wrong anchor overlap")
        scores[i] = int(value)
    mutual, anchored = {}, {}
    for i, j in combinations(range(15), 2):
        values = {inner(p, q) for p, q in product(blocks[i], blocks[j])}
        check(len(values) == 1, "Representative dependence")
        value, = values
        check(value == 1+gcd(16, i-j).bit_length(), "Wrong pair overlap")
        depth = 9 if (i % 2 == 0 or j % 2 == 0) and 3 not in (i % 4, j % 4) else 10
        total = scores[i]+scores[j]
        check((total <= 5) == (depth == 9), "Failed anchored rule")
        mutual.setdefault(int(value), Counter())[depth] += 1
        anchored.setdefault(total, Counter())[depth] += 1
    return dict(blocks=len(six), mutual=mutual, anchor_sum=anchored, anchor=anchor)
