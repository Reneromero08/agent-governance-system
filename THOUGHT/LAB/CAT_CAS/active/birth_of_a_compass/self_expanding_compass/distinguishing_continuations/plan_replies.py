"""Build candidate diagnostic trees on complete families of abstract continuations and wirings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use predicted replies to distinguish indistinguishable continuations and anonymous ports
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
from collections import defaultdict
from functools import lru_cache
from itertools import permutations
from random import Random

from local_menus import atlas

ORDERS = list(permutations(range(3)))


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


@lru_cache(None)
def dictionary():
    census,templates = atlas()
    check(sum(census.values())==127*126*125,"Incomplete census")
    profiles = sorted(p for p in templates if any(p))
    kinds = sorted({tuple(sorted(p)) for p in profiles})
    return dict(types=kinds,silent=census[(0,0,0,0)],
                entries=[dict(prediction=p,count=census[p],tables=templates[p],
                              orbit=kinds.index(tuple(sorted(p)))) for p in profiles])


def allowance(n):
    return (n+2)//3+1


def corners(s,d,a,b):
    return [a+s*b,(a^d)+s*b,a+s*(b^d),(a^d)+s*(b^d)]


def squares(s):
    for d in range(1,s):
        heads = [a for a in range(s) if a<a^d]
        for a in heads:
            for b in heads:
                yield d,a,b


def actions(r,mask):
    s = 1<<r
    result = []
    for d,a,b in squares(s):
        points = corners(s,d,a,b)
        for j,term in enumerate(dictionary()["entries"]):
            if not (mask>>term["orbit"]&1):
                continue
            cuts = [0]*4
            for world,response in zip(points,term["prediction"],strict=True):
                if response:
                    cuts[response] |= 1<<(2*world)
                    other = ((response&1)<<1)+(response>>1)
                    cuts[other] |= 2<<(2*world)
            cuts[0] = ~(cuts[1]|cuts[2]|cuts[3])
            result.append(((d,a,b,j),tuple(cuts)))
    return result


def plan(r,policy,seed=None):
    mask,order = policy
    n = 4**r
    catalogue = actions(r,mask)
    # No world index or true label is passed to this builder.
    # Skip actions constant zero throughout the remaining support.
    inverted = defaultdict(list)
    for i,(_,cuts) in enumerate(catalogue):
        bits = ~cuts[0]
        while bits:
            low = bits&-bits
            inverted[low.bit_length()-1].append(i)
            bits ^= low
    nodes = []
    work = 0
    missed = 0
    lengths = []
    rng = Random(seed)
    def grow(live,depth):
        nonlocal work,missed
        index = len(nodes)
        node = dict(family=hex(live))
        nodes.append(node)
        count = live.bit_count()
        if count==1:
            lengths.append(depth)
            return index
        if count>=n//4:
            pool = range(len(catalogue))
        else:
            ids = set()
            bits = live
            while bits:
                low = bits&-bits
                ids.update(inverted[low.bit_length()-1])
                bits ^= low
            pool = sorted(ids)
        best = None
        if seed is not None:
            pool = list(pool)
            rng.shuffle(pool)
        for i in pool:
            act,cuts = catalogue[i]
            work += 1
            groups = [live&c for c in cuts]
            sizes = [g.bit_count() for g in groups]
            worst = max(sizes)
            if worst==count:
                continue
            cost = worst,sum(k*k for k in sizes),-sizes.count(1)
            key = tuple(cost[k] for k in ORDERS[order])
            if best is None or key<best[0]:
                best = key,act,groups
                if seed is not None:
                    break
        if best is None:
            missed += count
            return index
        _,act,groups = best
        node["act"] = act
        node["next"] = [grow(g,depth+1) if g else None for g in groups]
        return index
    grow((1<<(2*n))-1,0)
    return dict(rank=r,nodes=nodes,catalogue=len(catalogue),compared=work,missed=missed,
                maximum=max(lengths,default=0),total=sum(lengths))


def fixed(r,budget):
    # Construct an equal-allowance fixed control after choosing a
    # policy. Use two intersecting pair tests for each triple.
    s = 1<<r
    alive = set(range(s*s))
    commands = []
    def pair(indices):
        required = tuple(2*int(i in indices) for i in range(4))
        return next(i for i,t in enumerate(dictionary()["entries"]) if t["prediction"]==required)
    for d,a,b in squares(s):
        group = corners(s,d,a,b)
        if set(group)<=alive and len(commands)+2<=budget:
            commands.extend([(d,a,b,pair((1,2))),(d,a,b,pair((2,3)))])
            alive.difference_update(group[1:])
    if len(commands)<budget:
        world = min(alive)
        a,b = world%s,world//s
        index = (a&1)+2*(b&1)
        commands.append((1,a&~1,b&~1,pair((index,))))
    check(len(commands)==budget,"Fixed control capacity")
    return commands


def learn():
    types = len(dictionary()["types"])
    trials = []
    for mask in range(1,1<<types):
        for order in range(len(ORDERS)):
            program = mask,order
            pair = [plan(r,program) for r in (1,2)]
            rank = (sum(g["missed"] for g in pair),max(g["maximum"] for g in pair),
                    sum(g["total"] for g in pair),mask.bit_count())
            trials.append(dict(program=program,rank=rank,
                               evidence=[{k:v for k,v in g.items() if k!="nodes"} for g in pair]))
    winner = min(range(len(trials)),key=lambda i:trials[i]["rank"])
    best = trials[winner]
    return dict(winner=winner,program=best["program"],trials=trials,grammar=dictionary(),
                accepted=best["rank"][0]==0 and best["rank"][1]>1)
