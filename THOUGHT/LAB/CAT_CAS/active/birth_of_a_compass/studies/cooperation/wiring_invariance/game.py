"""Independently search deployment using reply supports and remaining copies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover the addressed setting without decoding the hidden wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import lru_cache

from wire import bits, insist


def game(panel, worlds, low, depth, mode="clean", *, witness=False):
    """Each setting has one row per fixed wiring, or one row with set-valued letters.

    A question in clean mode must agree across wirings for all rows still
    reachable with zero contradictions. In equal mode this extends to
    every live row. In switch mode a reply can have two honest values.
    """
    insist(mode in ("clean", "equal", "switch"), "Unknown policy constraint")
    insist(not witness or mode == "switch", "Witness uses the label-only switching game")
    members = tuple(bits(worlds))
    n = panel.n
    pairs = []
    for i in panel.names:
        for subset in ([members] if mode == "switch" else [(w,) for w in members]):
            seen = [frozenset(panel.tables[w][panel.index[i, j]]+1 for w in subset)
                    if i != j else frozenset() for j in panel.names]
            pairs.append((i, seen))
    stride = len(pairs)//n
    full = (1 << (2*len(pairs))) - 1
    first = sum(3 << (2*stride*i) for i in panel.names)
    clashes = [0]*len(pairs)
    for a, (i, x) in enumerate(pairs):
        for b, (j, y) in enumerate(pairs[:a]):
            if i != j and all(x[q] & y[q] for q in panel.names if q not in (i, j)):
                clashes[a] |= 1 << b

    @lru_cache(50000)
    def labels(rows):
        union = rows
        for k in range(1, stride):
            union |= rows >> (2*k)
        return union & first

    questions = []
    for j in panel.names:
        available = []
        # Enumerate subsets containing the first private name. Their
        # complements simply interchange children. Omit the full alphabet.
        for mask in range(1, (1 << (n.bit_length()+1))-1, 2):
            support = [0, 0]
            for a, (i, row) in enumerate(pairs):
                for bit in (0, 1):
                    letters = (bit,) if j == i else row[j]
                    for z in letters:
                        support[mask >> z & 1] |= 1 << (2*a+bit)
            zero, one = support
            insist(zero | one == full, "Lost a setting")
            available.append((zero, one, labels(zero) & labels(one), mask))
        questions.append(available)

    def adequate(clean, live, bank):
        tight = 0
        both = live & (live >> 1) & (full//3)
        while both:
            bit = both & -both
            both ^= bit
            k = bit.bit_length()-1
            index = k//2
            free = bank[pairs[index][0]]-1-((clean >> k) & 3).bit_count()
            if free < 0 or (not free and clashes[index] & tight):
                return False
            if not free:
                tight |= 1 << index
        return True

    counts = Counter()

    @lru_cache(150000)
    def acceptable(clean, live, bank, d):
        return (labels(live).bit_count()+d*labels(clean).bit_count() <= 1 << d
                and adequate(clean, live, bank))

    @lru_cache(180000)
    def win(clean, live, bank, d):
        if labels(live).bit_count() <= 1:
            return (128+live.bit_length()-1,) if witness else True
        options = []
        counts["states"] += 1
        restricted = live if mode == "equal" else clean if mode == "clean" else 0
        for j, column in enumerate(questions):
            if not bank[j]:
                continue
            rest = bank[:j]+(bank[j]-1,)+bank[j+1:]
            seen = set()
            for zero, one, diff, mask in column:
                # At any restricted prefix all wirings of a protected
                # setting remain possible by induction. One row suffices.
                if diff & restricted:
                    continue
                left, right = live & zero, live & one
                if left == live or right == live:
                    continue
                if left < right:
                    left, right = right, left
                if (left, right) in seen:
                    continue
                seen.add((left, right))
                counts["splits"] += 1
                if witness:
                    # Stress the converse. Prefer questions with two
                    # honest answers for a live label in the final six
                    # levels. Both children must also have forced labels.
                    a = clean & zero, clean | (live & zero), rest, d-1
                    b = clean & one, clean | (live & one), rest, d-1
                    if acceptable(*a) and acceptable(*b):
                        wa = a[1].bit_count()+(d-1)*a[0].bit_count()
                        wb = b[1].bit_count()+(d-1)*b[0].bit_count()
                        prefer = d <= 6 and bool(live & diff)
                        options.append((not prefer, wa+wb, max(wa, wb), j, mask, a, b))
                    continue
                if left.bit_count() < right.bit_count():
                    left, right = right, left
                a = clean & left, clean | left, rest, d-1
                b = clean & right, clean | right, rest, d-1
                if acceptable(*a) and acceptable(*b) and win(*a) and win(*b):
                    return True
        for _, _, _, j, mask, a, b in sorted(options):
            first = win(*a)
            if first:
                second = win(*b)
                if second:
                    return (j, mask)+first+second
        return False

    stock = tuple(3 if j in low else 4 for j in panel.names)
    possible = acceptable(full, full, stock, depth) and win(full, full, stock, depth)
    labels.cache_clear()
    acceptable.cache_clear()
    win.cache_clear()
    return possible, counts
