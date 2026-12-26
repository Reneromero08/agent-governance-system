"""Two reconstruction rules using only opaque tokens and undirected adjacency.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 blind reconstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter, defaultdict
from itertools import combinations


def graph(stream):
    adjacency = {}
    for a, b in zip(stream, stream[1:]):
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)
    return adjacency


def edges(g):
    return {(x, y) for x in g for y in g[x] if x < y}


def distances(g, x, ignore=()):
    queue = [x]
    d = {x: 0}
    for u in queue:
        for v in g[u]:
            if v not in d and (min(u,v), max(u,v)) not in ignore:
                queue.append(v)
                d[v] = d[u]+1
    return d


def metric_cuts(g):
    """A uses all shortest-path distances to split the endpoints of an edge."""
    d = {u: distances(g, u) for u in g}
    if any(len(row) != len(g) for row in d.values()):
        return []
    cuts = []
    for x, y in edges(g):
        if any(d[x][u] == d[y][u] for u in g):
            return []
        cuts.append({u for u in g if d[x][u] < d[y][u]})
    return cuts


def square_cuts(g):
    """B identifies opposite sides of four-cycles, then deletes an edge class."""
    opposite = defaultdict(set)
    remaining = edges(g)
    for a, b in remaining:
        for c in g[b]-{a}:
            for d in (g[c] & g[a])-{b}:
                opposite[a,b].add((min(c,d),max(c,d)))
    cuts = []
    while remaining:
        q = [min(remaining)]
        remaining.remove(q[0])
        for e in q:
            for v in opposite[e]:
                if v in remaining:
                    remaining.remove(v)
                    q.append(v)
        blocked = set(q)
        side = set(distances(g, q[0][0], blocked))
        if len(side) == len(g):
            return []
        cuts.append(side)
    return cuts


def recognize(g, method):
    """Return an exact binary product embedding, or abstain."""
    if not g or any(v in n for v,n in g.items()):
        return None
    proposed = {"A": metric_cuts, "B": square_cuts}[method](g)
    origin = min(g)
    sides = {tuple(sorted(set(g)-s if origin in s else s)) for s in proposed}
    if not sides or 2**len(sides) != len(g):
        return None
    parts = list(map(set, sorted(sides)))
    code = {x: tuple(int(x in s) for s in parts) for x in g}
    if len(set(code.values())) != len(g):
        return None
    for x,y in combinations(g,2):
        distance = sum(a != b for a,b in zip(code[x], code[y], strict=True))
        if (distance == 1) != (y in g[x]):
            return None
    return code


def select(before, columns, method):
    """Score each action without using any port, token or button semantics."""
    groups = Counter(before)
    total = sum(w*(w-1)//2 for w in groups.values())
    scores = []
    for result in columns:
        counts = Counter(zip(before, result, strict=True))
        if method == "A":
            scores.append(len(counts))
        elif method == "B":
            scores.append(total - sum(w*(w-1)//2 for w in counts.values()))
        elif method == "after":
            scores.append(len(set(result)))
        else:
            raise ValueError("Unknown selection method")
    return scores.index(max(scores)), scores.count(max(scores)), scores


def collisions(before):
    groups = defaultdict(list)
    for i, token in enumerate(before):
        groups[token].append(i)
    return [list(combinations(g, 2)) for g in groups.values() if len(g) > 1]


def split_mask(columns, pair):
    i, j = pair
    return sum(1 << k for k, col in enumerate(columns) if col[i] != col[j])


def lesson(before, columns, selection):
    """Four anchor row numbers. Remove duplicate witness masks within a class."""
    groups = []
    for pairs in collisions(before):
        first = {}
        for pair in pairs:
            mask = split_mask(columns, pair)
            if mask & (1 << selection):
                first.setdefault(mask, pair)
        if first:
            groups.append(first)
    candidates = (((s & t).bit_count(), tuple(sorted((p,q))))
                  for g,h in combinations(groups,2)
                  for s,p in g.items() for t,q in h.items())
    return min(candidates, default=(0,None))[1]


def student(columns):
    """The recipient sees just the four readings per button, in message order."""
    scores = [int(a != b)+int(c != d) for a,b,c,d in columns]
    return [i for i,s in enumerate(scores) if s == max(scores)]
