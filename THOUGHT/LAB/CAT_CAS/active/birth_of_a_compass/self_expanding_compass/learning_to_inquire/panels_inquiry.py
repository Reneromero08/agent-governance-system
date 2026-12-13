"""Build public catalogues for phase measurement and a delayed private context.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Device:
    # For each independent address, a table of signed 128-row decks.
    # Each deck is a bitset whose set entries are its physical rows.
    decks: tuple
    prices: tuple
    roles: tuple
    budget: int


def packed(mask):
    return sum(1 << i for i in range(256) if (mask & i).bit_count() % 2)


ODD = tuple(map(packed, range(256)))
ALL = (1 << 256)-1


def draw(stage, seed, kind="regular"):
    r = Random(seed)
    # At a public catalogue each receiver context has four decisions.
    # Hidden multiplicities affect the number of possible queried states.
    rows = []
    for context in range(1 if stage == 1 else 2):
        counts = [2]*4 if stage <= 2 else [1, 2, 3, 6]
        r.shuffle(counts)
        names = r.sample(range(4), 4)
        for y, count in enumerate(counts):
            rows.extend((context, y, names[y], j) for j in range(count))
    r.shuffle(rows)
    n = len(rows)
    roles = tuple((g, z) for g, y, z, j in rows)
    cols = [(1, [y >> bit & 1 for g, y, z, j in rows]) for bit in (0, 1)]
    if stage >= 2:
        cols.append((1, [g for g, y, z, j in rows]))
    if stage >= 1:
        cols.append((1, [j % 2 for g, y, z, j in rows]))
        for _ in range(6):
            noise = [0, 1]*(n//2)
            r.shuffle(noise)
            cols.append((1, noise))
    if stage == 3:
        for _ in range(5):
            cuts = [set(r.sample(range(4), 2)) for _ in range(2)]
            cols.append((2, [int(y in cuts[g]) for g, y, z, j in rows]))
    if kind == "silent":
        roles = tuple((g, 0) for g, z in roles)
    elif kind == "impossible":
        # An additional state with the same context and identical data.
        roles += ((roles[0][0], roles[0][1] ^ 1),)
        for price, col in cols:
            col.append(col[0])
    elif kind == "familiar":
        cols = cols[:2]
    r.shuffle(cols)
    prices, decks = [], []
    for price, col in cols:
        flip = r.randrange(2)
        mask = (1 << r.randrange(8) if kind == "familiar" else
                sum(1 << (2*i + r.randrange(2)) for i in range(4)))
        parity = ODD[mask]
        decks.append(tuple(parity if bit ^ flip else ALL ^ parity for bit in col))
        prices.append(price)
    return Device(tuple(decks), tuple(prices), roles, 2)


def cases(rd, offset, n, kind="regular"):
    return [draw(rd, 91100000+rd*100000+offset+i, kind) for i in range(n)]
