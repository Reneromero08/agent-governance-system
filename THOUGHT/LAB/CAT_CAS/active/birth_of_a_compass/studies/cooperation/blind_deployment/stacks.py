"""Stack independent four-family panels and verify a fixed list for any fault allowance.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from itertools import combinations, product
from random import Random

from groups import insist


def training(matrix, m, k):
    """Spend up to two bits on each of floor(k/2) groups in order."""
    known, paid = [], 0
    for b in range(min(k//2, m)):
        i = 4*b
        for j in (i+1, i+2):
            paid += 1
            if matrix[2*i][j] == 2:
                break
        else:
            j = i+3
        rest = tuple(x for x in range(i+1, i+4) if x != j)
        known.append(((i, j), rest))
    return tuple(known), paid


def questions(m, known, f):
    """Two local bits at a purchased family. Symbols 0 and 1 are private.

    Other symbols are actual class sizes. Inside a four-family group,
    they are 2 (partner) and 4 (other pair). Exterior sizes are at least 8.
    """
    def double(i, tag):
        return [(i, (0,)+tag), (i, (1,)+tag)]

    base = []
    for block in range(m):
        if block < len(known):
            for i, j in known[block]:
                base += double(i, (2,))+[(j, (1,))]
        else:
            i = 4*block
            base += double(i, (2, 4))+double(i+1, ())+double(i+2, ())+[(i+3, (1,))]
    markers = [(i, (u,)) for i in range(4*m) for u in (0, 1)]
    return tuple(base+markers*f)


def assemble(flags, seed, rig):
    # The hidden pairing is given by the mate of the first address
    # within each group. Higher forks successively join whole groups.
    n = 4*len(flags)
    rng = Random(seed)
    rows = [bytearray(n) for _ in range(2*n)]
    for j in range(n):
        names = rng.sample(range(256), n+2)
        names[:2] = sorted(names[:2])
        for i in range(n):
            a, b = i//4, j//4
            for u in (0, 1):
                if i == j:
                    size = u
                elif a == b:
                    size = 2 if (i ^ j) == flags[a] else 4
                else:
                    size = 8 if a > b else 8*b
                rows[2*i+u][j] = names[size if size <= 4 else 4+size//8]
    saved = rig.store(tuple(bytes(row) for row in rows))
    local = []
    for col in zip(*saved):
        freq = Counter(col)
        owned = sorted(v for v, cnt in freq.items() if cnt == 1)
        insist(len(owned) == 2, "Private labels")
        local.append({**freq, owned[0]: 0, owned[1]: 1})
    return tuple(tuple(code[z] for z, code in zip(row, local)) for row in saved)


def evaluate(rig, maximum=4):
    totals, grid = Counter(), {}
    for m in range(1, maximum+1):
        archives = [assemble(flags, 12101000+100*m+j, rig)
                    for j, flags in enumerate(product((1, 2, 3), repeat=m))]
        totals.update(wirings=len(archives))
        for k in range(2*m+1):
            most = 0
            bank = None
            for f in range(4):
                decks = {}
                for matrix in archives:
                    known, paid = training(matrix, m, k)
                    most = max(most, paid)
                    listing = questions(m, known, f)
                    price = (8*f+6)*m + m-k//2
                    insist(paid <= k and len(listing) == price, "Wrong bill")
                    counts = Counter(i for i, _ in listing)
                    insist(len(counts) == 4*m and set(counts.values()) == {2*f+1, 2*f+2},
                           "Illegal procurement")
                    words = tuple(sum((row[i] in ok) << j for j, (i, ok) in enumerate(listing))
                                  for row in matrix)
                    insist(decks.setdefault(known, words) == words, "Code depends on a hidden pairing")
                    totals["codes"] += 1
                    if f == 1:
                        bank = price
                        # Guaranteed distance allows a syndrome table. Check
                        # every individual flipped copy and the clean answer.
                        lookup = {}
                        for x, w in enumerate(decks[known]):
                            for j in range(price+1):
                                received = w ^ ((1 << j) if j < price else 0)
                                insist(lookup.setdefault(received, x) == x, "Decoding failure")
                        totals["assignments"] += len(lookup)
                for words in decks.values():
                    dist = min((x ^ y).bit_count() for x, y in combinations(words, 2))
                    insist(dist == 2*f+1, "Insufficient distance")
                    totals["distances"] += 1
            grid[m, k] = (bank, most)
    return dict(totals=totals, one_fault=[[*x, *v] for x, v in sorted(grid.items())])
