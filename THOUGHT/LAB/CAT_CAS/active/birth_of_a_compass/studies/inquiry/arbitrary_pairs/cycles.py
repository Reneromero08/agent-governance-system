"""Check every assignment of the square tournament to a placement graph.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B census.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 seek a cheaper calibration using arbitrary pairs of the original observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from itertools import combinations, permutations

from layouts import PAIR, fork, require


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def squares(r):
    residues = {i*i % r for i in range(1, r)}
    rows = [sum(1 << j for j in range(r) if (j-i) % r in residues) for i in range(r)]
    require(all(row.bit_count() == r//2 for row in rows) and
            all((rows[i] >> j ^ rows[j] >> i) & 1 for i, j in combinations(range(r), 2)),
            "Expected a regular tournament")
    return rows


def exceptional():
    apart = fork((PAIR,), (PAIR,))
    return (fork((PAIR, apart), (apart,)),)


def find_acyclic(edges, rows):
    """Try to realize a DAG. A directed cycle in any partial assignment persists."""
    r = len(rows)
    # Translation fixes the first image. Multiplication by a square can
    # then send the second to either 1 or a representative nonsquare.
    scale = {i for i in range(1, r) if rows[0] >> i & 1}
    other = next(i for i in range(1, r) if i not in scale)
    require(scale | {i*other % r for i in scale} == set(range(1, r)), "Missing orbit")
    order = []
    pending = (1 << r)-1
    while pending:
        i = max(bits(pending),
                key=lambda v: ((edges[v] & ~pending).bit_count(), edges[v].bit_count()))
        order.append(i)
        pending ^= 1 << i
    colors = [0]*r

    def visit(k, left, reach):
        if k == r:
            return tuple(colors)
        i = order[k]
        possible = (1 if k == 0 else (2 | (1 << other)) if k == 1 else left)
        neighbors = [j for j in order[:k] if edges[i] >> j & 1]
        for x in bits(possible):
            colors[i] = x
            incoming = outgoing = 0
            for j in neighbors:
                if rows[x] >> colors[j] & 1:
                    outgoing |= reach[j] | (1 << j)
                else:
                    incoming |= 1 << j
            if incoming & outgoing:
                continue
            nxt = list(reach)
            nxt[i] = outgoing
            for j in order[:k]:
                if (reach[j] | (1 << j)) & incoming:
                    nxt[j] |= outgoing | (1 << i)
            solution = visit(k+1, left ^ (1 << x), nxt)
            if solution:
                return solution
        return None
    return visit(0, (1 << r)-1, [0]*r)


def dense(edges):
    """A subgraph with minimum degree over r//2 cannot even have a sink."""
    r = len(edges)
    live = (1 << r)-1
    while live:
        smaller = sum(1 << i for i in bits(live) if (edges[i] & live).bit_count() > r//2)
        if smaller == live:
            return True
        live = smaller
    return False


def brute(edges, rows):
    """Independent topological elimination on every labeling, without symmetry."""
    r = len(edges)
    for p in permutations(range(r)):
        live = (1 << r)-1
        while live:
            for i in bits(live):
                if not any(rows[p[i]] >> p[j] & 1 for j in bits(live & edges[i])):
                    live ^= 1 << i
                    break
            else:
                break
        if not live:
            yield p


def triangles(p, rows):
    for x in (1, 2):
        for y in (5, 6):
            a, b, c = p[0], p[x], p[y]
            if (rows[a] >> b & 1) == (rows[b] >> c & 1) == (rows[c] >> a & 1):
                yield (0, x, y) if rows[a] >> b & 1 else (0, y, x)


def check_graphs(graphs, budget):
    """Delete all edges internal to each possible set of checked diagonals."""
    r = len(next(iter(graphs)))
    rows = squares(r)
    seen = set()
    shortcuts = 0
    exceptional_labels = 0
    for h in sorted(graphs):
        special = False
        for chosen in combinations(range(r), budget):
            mask = sum(1 << i for i in chosen)
            edges = tuple(v & ~mask if i in chosen else v for i, v in enumerate(h))
            if edges in seen:
                continue
            seen.add(edges)
            if dense(edges):
                shortcuts += 1
                solution = None
            else:
                solution = find_acyclic(edges, rows)
            if r == 7:
                lost = list(brute(edges, rows))
                require(bool(lost) == bool(solution), "Search and exhaustive check disagree")
            if solution:
                require(r == 7 and budget == 0 and graphs[h] == [exceptional()],
                        ("Unexpected DAG", h, chosen, solution))
                require(solution in lost and all(len(list(triangles(p, rows))) == 2 for p in lost),
                        "Missing triple witness")
                special = True
                exceptional_labels += len(lost)
        if special:
            require(len(graphs[h]) == 1, "Other placements also need triples")
    return dict(marked_graphs=len(seen), degree_checks=shortcuts,
                acyclic_labelings=exceptional_labels)
