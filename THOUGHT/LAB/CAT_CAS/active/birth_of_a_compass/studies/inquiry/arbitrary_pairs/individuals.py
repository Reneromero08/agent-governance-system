"""Cross-check the capacity computation by placing individuals on numbered octets.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B census.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 seek a cheaper calibration using arbitrary pairs of the original observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from itertools import combinations

from cycles import bits
from layouts import FREE, PAIR, SPLIT, require


def assignments(m, forest, graph, digest):
    """Rebuild distance domains. Produce one actual row per retained edge."""
    r = len(graph)
    def individuals(parts):
        return sum((individuals(part[1])+individuals(part[2]) if part[0] == SPLIT
                    else int(part == FREE)) for part in parts)
    total = r + individuals(forest)
    names = [iter(range(r)), iter(range(r, total))]
    limits = []

    def unpack(parts, size):
        indices = []
        for item in parts:
            if item[0] != SPLIT:
                require(item in (PAIR, FREE), "Bad leaf")
                indices.append(next(names[int(item == FREE)]))
                continue
            a, b = (unpack(side, size//2) for side in item[1:])
            limits.extend((i, j, 0, size//2) for group in (a, b)
                          for i, j in combinations(group, 2))
            limits.extend((i, j, size//2, size) for i in a for j in b)
            indices.extend(a+b)
        return indices

    unpack(forest, m)
    links = [[] for _ in range(total)]
    for i, j, lo, hi in limits:
        legal = [sum(1 << y for y in range(m) if lo <= x ^ y < hi) for x in range(m)]
        links[i].append((j, legal))
        links[j].append((i, legal))

    def locate(pair):
        tags = [-1]*total
        cap = [[2]*m, [4]*m]
        allowed = [(1 << m)-1]*total
        for i in pair:
            allowed[i] = 1

        def visit(remaining, masks, space):
            if not remaining:
                return True
            i = min(bits(remaining), key=lambda x: (
                (masks[x] & space[x >= r]).bit_count(), -len(links[x])))
            kind = int(i >= r)
            for x in bits(masks[i] & space[kind]):
                updated = list(masks)
                for j, legal in links[i]:
                    updated[j] &= legal[x]
                tags[i] = x
                cap[kind][x] -= 1
                room = list(space)
                if not cap[kind][x]:
                    room[kind] ^= 1 << x
                if visit(remaining ^ (1 << i), updated, room):
                    return True
                cap[kind][x] += 1
            return False

        require(visit((1 << total)-1, allowed, [(1 << m)-1]*2), ("No layout", pair, forest))
        require(all(lo <= tags[i] ^ tags[j] < hi for i, j, lo, hi in limits)
                and all(tags[i] == 0 for i in pair)
                and all(tags[:r].count(x) <= 2 and tags[r:].count(x) <= 4 for x in range(m)),
                "Witness violates constraints")
        digest.update(bytes([total, *pair, *tags]))

    edges = [(i, j) for i, j in combinations(range(r), 2) if graph[i] >> j & 1]
    for pair in edges:
        locate(pair)
    return len(edges)
