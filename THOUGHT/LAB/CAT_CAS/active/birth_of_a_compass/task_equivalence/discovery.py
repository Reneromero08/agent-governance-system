"""Infer the unresolved groups and a sufficient action record from binary observations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from collections import defaultdict
from itertools import combinations
from typing import NamedTuple


class Block(NamedTuple):
    families: tuple
    tokens: tuple


class Geometry(NamedTuple):
    symbols: tuple
    pairs: tuple
    blocks: tuple


def measure(width, count, ask):
    """Use one reply on each of three copies to read a local letter."""
    return tuple(bytes(sum(ask(x, p, k, subset) << k
                           for k, subset in enumerate((42, 76, 112)))
                       for p in range(width)) for x in range(count))


def infer(matrix):
    """Identify a family by two settings only this family distinguishes."""
    width = len(matrix[0])
    if not all(len(row) == width and max(row) < 7 for row in matrix):
        raise ValueError("Invalid calibration")
    tokens, columns = range(len(matrix)), range(width)
    difference = {}
    own = defaultdict(list)
    for x, y in combinations(tokens, 2):
        split = frozenset(p for p in columns if matrix[x][p] != matrix[y][p])
        if not split:
            raise ValueError("Repeated row")
        difference[x, y] = difference[y, x] = split
        if len(split) == 1:
            p, = split
            own[p].append((x, y))
    if any(len(own[p]) != 1 for p in columns):
        raise ValueError("No unique pair per family")
    pairs = tuple(own[p][0] for p in columns)
    if sorted(x for pair in pairs for x in pair) != list(tokens):
        raise ValueError("Pairs do not partition the calibration tokens")

    links = defaultdict(list)
    for p, q in combinations(columns, 2):
        if all(difference[x, y] == {p, q} for x in pairs[p] for y in pairs[q]):
            links[p].append(q)
            links[q].append(p)
    blocks = []
    for p in columns:
        if len(links[p]) > 1:
            raise ValueError("Unexpected branching")
        if links[p] and links[p][0] < p:
            continue
        group = (p, *links[p])
        local = tuple(x for q in group for x in pairs[q])
        for q in group:
            for x in pairs[q]:
                if sum(row[q] == matrix[x][q] for row in matrix) != 1:
                    raise ValueError("Missing private symbol")
            if len(group) == 2:
                other = set(local)-set(pairs[q])
                letters = {matrix[x][q] for x in other}
                if len(letters) != 1 or any(matrix[x][q] in letters for x in tokens if x not in other):
                    raise ValueError("Neighbor signature is not local")
        blocks.append(Block(group, local))
    if sum(len(b.families) == 1 for b in blocks) != 1:
        raise ValueError("Expected one unpaired family")
    return Geometry(tuple(matrix), pairs, tuple(blocks))


def bounds(blocks, yes, possible):
    """Tight extra-copy interval when only nonempty action sets are promised."""
    if not all(y and y & p == y for y, p in zip(yes, possible, strict=True)):
        raise ValueError("Need a consistent success for every token")

    def cost(masks):
        return sum(len(b.families) == 2 and not any(masks[x] & masks[y]
                   for x, y in combinations(b.tokens, 2)) for b in blocks)

    return cost(possible), cost(yes)


def learn(geometry, commands, ask):
    mask = (1 << commands)-1
    yes = [0]*len(geometry.symbols)
    possible = [mask]*len(yes)
    log = []

    def test(x, action):
        flag = 1 << action
        if not (possible[x] ^ yes[x]) & flag:
            raise ValueError("Repeated training purchase")
        result = ask(x, action)
        if result not in (0, 1):
            raise ValueError("Invalid reward")
        log.append((x, action, int(result)))
        if result:
            yes[x] |= flag
        else:
            possible[x] ^= flag

    for x in range(len(yes)):
        for a in range(commands):
            test(x, a)
            if yes[x]:
                break
    before = bounds(geometry.blocks, yes, possible)
    first = len(log)
    initial = tuple(yes), tuple(possible)
    for block in geometry.blocks:
        low, high = bounds((block,), yes, possible)
        if low == high:
            continue
        # Try known successes first. In a fresh column at least two
        # rows must still be possible for the answer to matter.
        def priority(a):
            return (-sum((yes[x] >> a) & 1 for x in block.tokens),
                    -sum((possible[x] >> a) & 1 for x in block.tokens), a)

        for a in sorted(range(commands), key=priority):
            flag = 1 << a
            alive = [x for x in block.tokens if possible[x] & flag]
            hits = sum(bool(yes[x] & flag) for x in alive)
            pending = [x for x in alive if not yes[x] & flag]
            while hits < 2 and hits+len(pending) >= 2:
                x = pending.pop()
                test(x, a)
                hits += int(bool(yes[x] & flag))
            if hits == 2:
                break
    low, high = bounds(geometry.blocks, yes, possible)
    if low != high:
        raise ValueError("Unresolved purchase decision")
    return tuple(yes), dict(first=first, before=before, final=low, paid=len(log)), initial, log
