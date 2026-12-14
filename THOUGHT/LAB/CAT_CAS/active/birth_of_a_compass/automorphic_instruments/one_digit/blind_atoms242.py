"""Infer symmetries from untyped cells and comparisons. Standalone stdlib worker.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh mask_atoms242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover relabelings from anonymous incidence and recorder conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter
from itertools import combinations, product
import json
import sys


def pack(groups):
    return tuple(sorted(tuple(sorted(g)) for g in groups))


def covers(universe, parts):
    """Every unordered partition by disjoint allowed parts, once."""
    if not universe:
        yield ()
        return
    pivot = min(universe)
    for p in parts:
        if pivot in p and p<=universe:
            for rest in covers(universe-p,parts):
                yield (tuple(sorted(p)),)+rest


def systems(records):
    """A source contributes exactly one atom to every observed cell.
    Return every decomposition satisfying that hypothesis, including ties.
    """
    cells = {frozenset(cell) for record in records for cell in record}
    atoms = frozenset().union(*cells)
    sizes = {len(record) for record in records}
    if len(sizes)!=1 or not cells:
        raise ValueError("Inconsistent assignment sizes")
    n = sizes.pop()
    for record in records:
        if sorted(x for cell in record for x in cell)!=sorted(atoms):
            raise ValueError("Record does not cover the atoms once")
    parts = [frozenset(s) for s in combinations(sorted(atoms),n)
             if all(len(c.intersection(s))==1 for c in cells)]
    return tuple(covers(atoms,parts))


def complete(blocks):
    """Allow every exact cover satisfying the inferred incidence constraints."""
    cells = tuple(map(frozenset,product(*blocks)))
    return sorted(covers(frozenset().union(*cells),cells))


def transport(record, move):
    return pack([move[x] for x in c] for c in record)


def automorphisms(records):
    """Search over arbitrary atom bijections. Incidence multiplicity is a
    necessary pruning condition. Check whole records before accepting."""
    atoms = sorted({a for r in records for c in r for a in c})
    weight = Counter((a,b) for r in records for c in r for a in c for b in c)
    index = {r:i for i,r in enumerate(records)}
    move = {}

    def search(remaining):
        if not remaining:
            images = tuple(index.get(transport(r,move)) for r in records)
            if None not in images:
                yield tuple(move[a] for a in atoms),images
            return
        a = atoms[len(move)]
        for b in sorted(remaining):
            if all(weight[a,u]==weight[b,v] for u,v in move.items()):
                move[a] = b
                yield from search(remaining-{b})
                del move[a]

    return dict(search(set(atoms)))


def local_actions(maps):
    """Generic locality prior. Close the smallest non-identity changes."""
    identity = tuple(sorted(next(iter(maps))))
    def cost(m):
        return sum(x!=y for x,y in zip(identity,m,strict=True))
    size = min(cost(m) for m in maps if m!=identity)
    moves = sorted(m for m in maps if cost(m)==size)
    todo = [identity]
    found = set(todo)
    for g in todo:
        for m in moves:
            h = tuple(m[i] for i in g)
            if h not in maps:
                raise ValueError("Not closed under composition")
            if h not in found:
                found.add(h)
                todo.append(h)
    return moves,{m:maps[m] for m in sorted(found)}


def pushed(pair,action):
    x,y = pair
    return tuple(sorted((action[x],action[y])))


def orbits(pairs,actions):
    unseen = set(pairs)
    classes = []
    while unseen:
        a = min(unseen)
        family = frozenset(pushed(a,m) for m in actions)
        if not family<=unseen:
            raise ValueError("Overlapping pair orbits")
        unseen -= family
        classes.append(family)
    return classes


def close(n,edges):
    """Equal messages must be transitive. Components give the least completion."""
    parent = list(range(n))
    def rep(a):
        while parent[a]!=a:
            a = parent[a]
        return a
    for i,j in edges:
        parent[rep(i)] = rep(j)
    return frozenset((i,j) for i,j in combinations(range(n),2) if rep(i)==rep(j))


def candidates(n,families,known):
    """Enumerate every invariant equality relation, allowing extra collisions."""
    choices = []
    for family in families:
        values = {known[pair] for pair in family if pair in known}
        if len(values)>1:
            return []
        choices.append(sorted(values) if values else [False,True])
    out = []
    for bits in product(*choices):
        edges = frozenset().union(*(o for bit,o in zip(bits,families,strict=True) if bit))
        if close(n,edges)==edges:
            out.append(edges)
    return sorted(out,key=lambda r:(len(r),sorted(r)))


def decision(rules,pairs,allowed):
    """Minimum worst-case extra comparisons to identify the relation."""
    cuts = {}
    for p in sorted(allowed):
        key = frozenset(i for i,r in enumerate(rules) if p in r)
        if key and len(key)<len(rules):
            cuts.setdefault(key,p)
    cache = {}
    def solve(ids):
        if ids in cache:
            return cache[ids]
        if len(ids)==1:
            return dict(depth=0,leaf=min(ids))
        best = None
        for key,p in cuts.items():
            if not ids&key or not ids-key:
                continue
            yes,no = solve(ids&key),solve(ids-key)
            if yes is None or no is None:
                continue
            depth = 1+max(yes["depth"],no["depth"])
            if best is None or depth<best["depth"]:
                best = dict(depth=depth,query=p,yes=yes,no=no)
        cache[ids] = best
        return best
    if not rules or not set(allowed)<=set(pairs):
        raise ValueError("Invalid version space")
    return solve(frozenset(range(len(rules))))


def infer(payload):
    seed = tuple(pack(row) for row in payload["collision"])
    records = sorted({pack(r) for r in payload["bags"]})
    options = systems(records)
    if len(options)!=1:
        return dict(unresolved_decompositions=len(options))
    blocks, = options
    worlds = complete(blocks)
    n = len(worlds)
    seed_edge = tuple(sorted(worlds.index(r) for r in seed))
    maps = automorphisms(worlds)
    moves,local = local_actions(maps)
    pairs = tuple(combinations(range(n),2))
    families = orbits(pairs,local.values())
    small = next(o for o in families if seed_edge in o)
    big = {pushed(seed_edge,m) for m in maps.values()}
    known = {}
    for a,b,bit in payload["comparisons"]:
        p = tuple(sorted((worlds.index(records[a]),worlds.index(records[b]))))
        if p in known and known[p]!=bit:
            raise ValueError("Inconsistent comparison")
        known[p] = bit
    if known.get(seed_edge)!=True:
        raise ValueError("Teaching collision is absent")
    models = candidates(n,families,known)
    if not models:
        return dict(contradiction=True,blocks=blocks,moves=moves)
    new = [p for p in pairs if p not in known]
    active = decision(models,pairs,new)
    shared = set.intersection(*(set(m) for m in models))
    possible = set.union(*(set(m) for m in models))
    fitted = close(n,small)
    sym = [m for m,f in maps.items() if all(pushed(p,f) in fitted for p in fitted)]
    return dict(blocks=blocks,worlds=worlds,observed=len(records),comparisons=len(known),
                positives=sum(known.values()),seed=seed_edge,seed_options=len(systems(seed)),
                raw_maps=len(automorphisms(records)),maps=len(maps),moves=moves,
                generated=len(local),preserving=len(sym),orbit_sizes=sorted(map(len,families)),
                seed_only_models=len(candidates(n,families,{seed_edge:True})),
                unconstrained_models=len(candidates(n,families,{})),
                fitted=sorted(fitted),generators_fit=fitted in models,
                all_maps_raw=sorted(big),all_maps_closure=sorted(close(n,big)),
                forced_equal=len(shared),forced_unequal=len(pairs)-len(possible),
                ambiguous=len(possible-shared),models=[sorted(m) for m in models],policy=active)


if __name__=="__main__":
    print(json.dumps(infer(json.load(sys.stdin)),sort_keys=True))
