"""Independent search for the largest compatible subgroup, without a locality prior.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh symmetry242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover relabelings from anonymous incidence and recorder conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import permutations, product
from blind_atoms242 import automorphisms, systems, complete, pack, close, pushed


def times(a,b):
    return tuple(a[i] for i in b)


def generate(unit,gens):
    group = {unit}
    todo = [unit]
    for g in todo:
        for s in gens:
            value = times(g,s)
            if value not in group:
                todo.append(value)
                group.add(value)
    return group


def cayley(maps):
    """Derive a small generating set with no supplied block actions."""
    elements = sorted(maps)
    unit = elements[0]
    if unit!=tuple(range(len(unit))):
        raise ValueError("Expected dense atom IDs")
    generators = []
    reached = {unit}
    for g in elements:
        if g not in reached:
            generators.append(g)
            reached = generate(unit,generators)
    if reached!=set(elements):
        raise ValueError("Incomplete structural action")
    for g in generators.copy():
        others = [h for h in generators if h!=g]
        if len(generate(unit,others))==len(elements):
            generators = others
    index = {g:i for i,g in enumerate(elements)}
    step = [tuple(index[times(g,s)] for s in generators) for g in elements]
    orders = [len(generate(unit,[g])) for g in generators]
    return elements,step,orders


def cosets(step,orders,index):
    """Every subgroup of index d is a point stabilizer in a transitive
    action on d positions. Try all images of the generators, enforcing
    every edge of the Cayley graph. No preselected physical symmetries.
    """
    unit = tuple(range(index))
    sizes = {g:len(generate(unit,[g])) for g in permutations(unit)}
    options = [[g for g,order in sizes.items() if k%order==0] for k in orders]
    def extend(gens):
        values = {0:unit}
        todo = [0]
        for src in todo:
            for i,j in enumerate(step[src]):
                value = times(values[src],gens[i])
                if j not in values:
                    values[j] = value
                    todo.append(j)
                elif values[j]!=value:
                    return None
        if len(todo)!=len(step):
            raise ValueError("Generators missed elements")
        return frozenset(i for i,g in values.items() if g[0]==0)
    groups = set()
    for gens in product(*options):
        if len({g[0] for g in generate(unit,gens)})<index:
            continue
        subgroup = extend(gens)
        if subgroup is not None:
            if len(subgroup)*index!=len(step):
                raise ValueError("Stabilizer size")
            groups.add(subgroup)
    return sorted(groups,key=sorted)


def solve(packet,extra,limit=3):
    """The extra information consists only of denied equalities between
    anonymous assignments. Every possible extension must contain the
    closure of the observed positives under its symmetry group.
    """
    records = sorted(pack(v) for v in packet["bags"])
    blocks, = systems(records)
    worlds = complete(blocks)
    maps = automorphisms(worlds)
    elements,step,orders = cayley(maps)
    positive,negative = set(),set()
    for x,y,b in packet["comparisons"]:
        pair = tuple(sorted((worlds.index(records[x]),worlds.index(records[y]))))
        (positive if b else negative).add(pair)
    logs = []
    for index in range(1,limit+1):
        candidates = cosets(step,orders,index)
        valid = []
        for h in candidates:
            orbit = {pushed(p,maps[elements[i]]) for p in positive for i in h}
            implied = close(len(worlds),orbit)
            if implied.isdisjoint(negative|set(extra)):
                valid.append((h,implied))
        logs.append(dict(index=index,size=len(maps)//index,
                         subgroups=len(candidates),consistent=len(valid)))
        if valid:
            return dict(generators=len(orders),search=logs,
                        survivors=[dict(maps=[elements[i] for i in sorted(h)],edges=sorted(v))
                                   for h,v in valid])
    return dict(generators=len(orders),search=logs,survivors=[])
