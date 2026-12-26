"""Check two-sheeted worlds using a third test based on distances from neighbors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 blind reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from hashlib import sha256

from blind import distances, recognize
from world import base_edges, check, navigation


def reference(g):
    """An origin and all its neighbors determine coordinates in any cube."""
    root = min(g)
    if len(g) != 2**len(g[root]):
        return False
    d = {v: distances(g,v) for v in g}
    if len(d[root]) != len(g):
        return False
    points = {u: {n for n in g[root] if d[n][u] < d[root][u]} for u in g}
    return all(len(points[u] ^ points[v]) == d[u][v] for u in g for v in g)


def free_edges():
    # Renaming the two sheets at a vertex toggles all incident switches.
    # A rooted spanning tree fixes this freedom up to a global exchange.
    visited = {0}
    edges = base_edges(4)
    while len(visited) < 8:
        e = next(pair for pair in edges if len(set(pair)&visited) == 1)
        edges.remove(e)
        visited.update(e)
    check(len(edges) == 9, "Wrong number of independent switches")
    return edges


def census():
    free = free_edges()
    count = Counter()
    transcript = sha256()
    positive = []
    for bits in range(1 << len(free)):
        g = navigation(4, {e for j,e in enumerate(free) if (bits >> j)&1})
        check(all(len(v) == 4 for v in g.values()), "Incorrect degree")
        connected = len(distances(g,0)) == len(g)
        cube = reference(g)
        if cube:
            positive.append(bits)
        verdicts = [recognize(g,m) is not None for m in "AB"]
        count["disagreements"] += int(verdicts != [cube,cube])
        count["disconnected" if not connected else "cubes" if cube else "other"] += 1
        transcript.update(bytes([connected,cube,*verdicts]))
    return dict(count, free=free, cube_masks=positive,
                all_lifts=2**len(base_edges(4)), sha256=transcript.hexdigest())
