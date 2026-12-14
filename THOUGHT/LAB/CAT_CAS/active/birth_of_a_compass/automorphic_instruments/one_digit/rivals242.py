"""Infer collision classes and compare their wave errors, with no access to grades.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh discover242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer the geometry of packet collisions from a failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import defaultdict, deque
from itertools import combinations, permutations, product

I = range(3)
P = tuple(permutations(I))
LINKS = tuple(product(range(len(P)),repeat=2))
PAIRS = tuple(combinations(LINKS,2))
ZERO = (0,0,0)


def rename(link, names):
    """Rename three lists independently, but consistently across assignments."""
    def move(code, before, after):
        order = [None]*len(I)
        for i,j in enumerate(P[code]):
            order[before[i]] = after[j]
        return P.index(tuple(order))
    x,y,z = names
    p,u = link
    return move(p,x,y),move(u,y,z)


def orbit(pair):
    if tuple(sorted(pair)) not in PAIRS:
        raise ValueError("Need two distinct assignments")
    return frozenset(tuple(sorted(rename(link,r) for link in pair))
                     for r in product(P,repeat=3))


def partition(edges):
    """Only accept equivalence classes. Do not silently complete a partial clique."""
    groups = []
    for link in LINKS:
        if any(link in c for c in groups):
            continue
        group = {link}
        for pair in edges:
            if link in pair:
                group.update(pair)
        groups.append(tuple(sorted(group)))
    if (sum(map(len,groups))!=len(LINKS)
            or set(edges)!={p for g in groups for p in combinations(g,2)}):
        raise ValueError("Inconsistent collision relation")
    return tuple(groups)


def graph(pair, origin):
    """Three lists of reports. Each edge bounds an absolute scalar difference.

    The tuple counts units of wave, x and inferred (y,pilot) error, in order.
    Without an origin, only the direct wave to x-report guarantee survives.
    """
    g = defaultdict(dict)

    def join(a,b,units):
        g[a][b] = g[b][a] = units

    assignments = set(pair)
    if origin is not None:
        assignments.add(origin)
    for p,u in sorted(assignments):
        for i,j in enumerate(P[p]):
            value = ("value",p,u,i)
            join(value,("x",i),(0,1,0))
            join(value,("packet",j,P[u][j]),(0,0,1))
            if (p,u)==origin:
                join(("wave",i),value,(1,0,0))
    if origin is None:
        for i in I:
            join(("wave",i),("x",i),(1,1,0))
    return g


def below(a,b):
    return all(x<=y for x,y in zip(a,b,strict=True))


def routes(g, start):
    """Add along paths. Keep all incomparable bounds, including equal-cost ties
    with different error counts. Positive-length loops are dominated."""
    costs = defaultdict(set)
    costs[start].add(ZERO)
    queue = deque([(start,ZERO)])
    while queue:
        node,spent = queue.popleft()
        if spent not in costs[node]:
            continue
        for other,step in g[node].items():
            new = tuple(a+b for a,b in zip(spent,step,strict=True))
            old = costs[other]
            if any(below(x,new) for x in old):
                continue
            costs[other] = {x for x in old if not below(new,x)} | {new}
            queue.append((other,new))
    return costs


def diameter(pair, origin):
    """Maximum over wave pairs of minimum path sums. Empty inner set = infinity."""
    g = graph(pair,origin)
    distances = set()
    for i in I:
        paths = routes(g,("wave",i))
        for j in range(i):
            distances.add(tuple(sorted(paths["wave",j])))

    def dominated(a,b):
        # min(a) <= min(b) for every nonnegative instrument setting.
        return all(any(below(x,y) for x in a) for y in b)

    return tuple(sorted(a for a in distances
                        if not any(a!=b and dominated(a,b) for b in distances)))


def price(expression, widths):
    if len(widths)!=3 or min(widths)<0:
        raise ValueError("Invalid radii")
    def dot(path):
        return sum(a*b for a,b in zip(path,widths,strict=True))
    return max(min(map(dot,alternatives),default=float("inf")) for alternatives in expression)


def learn(example):
    """Infer a candidate relation and group proofs before assigning them meaning."""
    edges = sorted(orbit(example))
    classes = partition(edges)
    profiles = defaultdict(list)
    for pair in edges:
        profiles[diameter(pair,LINKS[0])].append(pair)
    return classes,dict(profiles)
