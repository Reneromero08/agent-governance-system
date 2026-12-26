"""Count compatible hidden address assignments by octet packing.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose reliable questions from observed comparisons to recover a wiring-independent controller
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, permutations
from math import factorial

from question_plan import bits, insist


@lru_cache(None)
def local_patterns(k):
    """Enumerate every injection of k labeled, oriented pairs into eight leaves."""
    weight = Counter()
    for layout in permutations(range(8), 2*k):
        a, b = layout[:k], layout[k:]
        levels = [[(q ^ x).bit_length() for x in a] for q in b]
        if any(levels[i][i] == 2 for i in range(k)):
            continue
        required = tuple((i, j) for i, j in permutations(range(k), 2) if levels[i][j] != 2)
        if any((j, i) in required for i, j in required):
            continue
        short = sum(1 << i for i in range(k) if levels[i][i] == 1)
        weight[required, short] += 1
    return weight


def population(p):
    """Return counts indexed by the mask of sibling pairs. Free names marginalized."""
    insist(not local_patterns(4), "Omitted feasible four-pair octet")
    groups = {}
    for k in range(1, 4):
        for indices in combinations(range(p.r), k):
            group = sum(1 << i for i in indices)
            counts = Counter()
            for (needed, mask), count in local_patterns(k).items():
                if all(p.rows[indices[i]] >> indices[j] & 1 for i, j in needed):
                    counts[sum(1 << indices[i] for i in bits(mask))] += count
            groups[group] = counts

    @lru_cache(None)
    def place(live, available):
        if not live:
            return {0: 1}
        if live.bit_count() > 3*available:
            return {}
        # The least remaining index occupies one of the labeled free octets.
        first = live & -live
        choices = tuple(bits(live ^ first))
        counts = Counter()
        for k in range(3):
            for others in combinations(choices, k):
                group = first | sum(1 << i for i in others)
                for short, weight in groups[group].items():
                    for more, count in place(live ^ group, available-1).items():
                        counts[short | more] += available*weight*count
        return counts

    out = dict(place(p.full, p.n//8))
    place.cache_clear()
    insist(out.get(0, 0) > 0, "Missing all-long assignment")
    return out


def anchored(p):
    """Independent direct census of small cases, translating A0 to zero by XOR."""
    counts = Counter()
    low, high = [], []
    def visit(free, short):
        i = len(low)
        if i == p.r:
            counts[short] += p.n
            return
        for a in (bits(free) if i else [0]):
            if any(not (p.rows[j] >> i & 1) and (b ^ a).bit_length() in (1, 3)
                   for j, b in enumerate(high)):
                continue
            for b in bits(free ^ (1 << a)):
                d = (a ^ b).bit_length()
                if d not in (1, 3):
                    continue
                if any(not (p.rows[i] >> j & 1) and (b ^ z).bit_length() in (1, 3)
                       for j, z in enumerate(low)):
                    continue
                low.append(a)
                high.append(b)
                visit(free ^ (1 << a) ^ (1 << b), short | ((d == 1) << i))
                low.pop()
                high.pop()
    visit((1 << p.n)-1, 0)
    return dict(counts)


def wirings(p, counts):
    total = sum(counts.values())*factorial(p.n-2*p.r)
    distinct, rem = divmod(total, 1 << (p.n-1))
    insist(not rem, "Unequal tree multiplicity")
    return distinct


def reply_words(p, cells):
    """Project local legal patterns to the paid original comparisons."""
    index = {edge: 1 << j for j, edge in enumerate(cells)}
    groups = {}
    for k in range(1, 4):
        for labels in combinations(range(p.r), k):
            group = sum(1 << i for i in labels)
            words = set()
            for needed, _ in local_patterns(k):
                arcs = tuple((labels[i], labels[j]) for i, j in needed)
                if all(p.rows[i] >> j & 1 for i, j in arcs):
                    words.add(sum(index.get(e, 0) for e in arcs))
            groups[group] = words

    @lru_cache(None)
    def place(live, available):
        if not live:
            return {0}
        if live.bit_count() > 3*available:
            return set()
        first = live & -live
        choices = tuple(bits(live ^ first))
        words = set()
        for k in range(3):
            for others in combinations(choices, k):
                group = first | sum(1 << i for i in others)
                for word in groups[group]:
                    words.update(word | tail for tail in place(live ^ group, available-1))
        return words

    words = place(p.full, p.n//8)
    place.cache_clear()
    return sorted(words)
