"""Independently certify the graph obstruction by counting missing edges.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B bounds.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 seek a cheaper calibration using arbitrary pairs of the original observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from collections import Counter
from functools import cache
from hashlib import sha256
from itertools import combinations, permutations
import json

from census import HERE, bench
from layouts import moves, neighbors, reply, require


def sources():
    files = ("bounds.py", "layouts.py", "census.json", "results.json")
    return {p: sha256((HERE/p).read_bytes()).hexdigest() for p in files}


def small(graph, arrows, reference):
    """Independent transitive closure for the residual seven-index cases."""
    require(len(graph) == 7, "Large graph unresolved")
    acyclic = 0
    for p in permutations(range(7)):
        reach = [{j for j in range(7) if graph[i] >> j & 1 and p[j] in arrows[p[i]]}
                 for i in range(7)]
        for through in range(7):
            for row in reach:
                if through in row:
                    row.update(reach[through])
        if any(i in row for i, row in enumerate(reach)):
            continue
        acyclic += 1
        require(list(graph) == reference["graph"], "New exception")
        feasible = 0
        for name in reference["witnesses"]:
            a, b, c = (p[int(i)] for i in name)
            feasible += int(b in arrows[a] and c in arrows[b] and a in arrows[c])
        require(feasible == 2, "No physical witnesses")
    return acyclic


def bounds(r, reference, exception):
    # Work with sets of actual residue labels. Use the FIRST vertex of
    # an order and count all arrows into it, then the remaining order.
    vertices = tuple(range(r))
    arrows = [{(i+a*a) % r for a in range(1, r)} for i in vertices]

    @cache
    def minimum(live, marked):
        if not live:
            return 0
        def first(i):
            incoming = sum(i in arrows[j] and (i not in marked or j not in marked)
                           for j in live)
            return incoming + minimum(live-{i}, marked-{i})
        return min(first(i) for i in live)

    @cache
    def floor(size, d):
        return min(minimum(frozenset(t), frozenset(marked))
                   for t in combinations(vertices, size) for marked in combinations(t, d))

    def certify(h, d):
        for size in range(r, d, -1):
            lower = floor(size, d)
            if not lower:
                break
            for group in combinations(vertices, size):
                missing = sum(not (h[i] >> j & 1) for i, j in combinations(group, 2))
                if missing < lower:
                    return size
        return 0

    m = r-3
    out = []
    states = {()}
    for depth, level in enumerate(reference):
        d = r-2-depth
        graphs = {neighbors(m, s) for s in states}
        require(depth == level["depth"] and len(states) == level["states"] and
                len(graphs) == level["graphs"], "History classes changed")
        by_size, unproved = Counter(), []
        lost = 0
        for h in sorted(graphs):
            size = certify(h, d)
            if size:
                by_size[size] += 1
            else:
                require(r == 7 and d == 0, "Counting did not settle this case")
                unproved.append(list(h))
                lost += small(h, arrows, exception)
        require(lost == level["acyclic_labelings"], "Closure disagrees")
        max_missing = max((r*(r-1)-sum(row.bit_count() for row in h))//2 for h in graphs)
        out.append(dict(depth=depth, allowed_marks=d, max_missing=max_missing,
                        minimum_backwards=floor(r, d), proved_by_size=dict(by_size),
                        closure_only=unproved, acyclic_labelings=lost))
        print(r, depth, by_size, len(unproved), lost, flush=True)
        if d:
            states = {opts[reply(m, opts)] for s in states for opts in moves(m, s)}
    require(len(out) == r-1, "Incomplete horizon")
    minimum.cache_clear()
    return out


def evaluate():
    pinned = sources()
    census = json.loads((HERE/"census.json").read_bytes())["panels"]
    example = json.loads((HERE/"results.json").read_bytes())["panels"]["7"]["triple"]
    data = {r: bounds(r, census[str(r)]["levels"], example) for r in (7, 11)}
    require(pinned == sources(), "Source drift")
    return dict(sources=pinned, panels=data)


if __name__ == "__main__":
    options = bench.options()
    bench.write_or_check(evaluate(), str(HERE/"bounds.json"), options.write)
