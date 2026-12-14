"""Two development batches and disjoint transfer fixed before fitting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reconstruct the objects of search from failed proposals and keep the whole set of surviving interpretations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary choices on directed records in software under a fixed conservation law
"""
from collections import Counter
from random import Random


def valid(n,arcs):
    if not all(0<=a<n-1 and 0<b<n and a!=b for a,b in arcs):
        raise ValueError("Illegal record")
    return n,tuple(arcs)


def random_graph(n,rng,repeat,degree):
    arcs = []
    for i in range(n-1):
        dest = [j for j in range(1,n) if i!=j]
        for j in rng.sample(dest,rng.randint(0,min(len(dest),degree))):
            arcs.extend([(i,j)]*(rng.randint(1,repeat) if repeat>1 else 1))
    rng.shuffle(arcs)
    return valid(n,arcs)


def batch(index):
    if index==0:
        examples = [valid(2,[(0,1)]),valid(3,[(0,1)]),valid(3,[(1,2)]),
                    valid(3,[(0,1),(1,2)]),valid(4,[(0,1),(1,2),(2,3)]),
                    valid(4,[(2,3),(0,1),(0,2),(2,1),(1,3)]),
                    valid(6,[(1,3),(3,5),(0,1),(3,4),(4,5),(2,3),(0,2)])]
        pool = [(a,b) for a in range(3) for b in range(1,4) if a!=b]
        for z in range(1<<len(pool)):
            examples.append(valid(4,[arc for k,arc in enumerate(pool) if z>>k&1]))
        rng = Random(4438902)
        for _ in range(80):
            examples.append(random_graph(6,rng,1,4))
    elif index==1:
        examples = [valid(3,[(0,1),(0,1),(1,2)]),valid(3,[(1,2),(1,2),(0,1)]),
                    valid(4,[(0,1)]*2+[(1,2)]*3+[(2,3)]*2)]
        rng = Random(4438903)
        for _ in range(80):
            n,edges = random_graph(6,rng,3,3)
            if max(Counter(edges).values(),default=0)>1:
                examples.append((n,edges))
    else:
        raise ValueError("Unknown batch")
    return list(dict.fromkeys(examples))


def transfer():
    import networkx as nx
    atlas = [g for g in nx.graph_atlas_g() if len(g)==7]
    if len(atlas)!=1044:
        raise ValueError("Changed atlas population")
    for i,g in enumerate(atlas):
        for multi in (False,True):
            rng = Random(6347720+2*i+multi)
            order = list(range(7))
            rng.shuffle(order)
            edges = []
            for a,b in sorted(g.edges()):
                u,v = sorted((order[a],order[b]))
                edges.extend([(u,v)]*(rng.randint(1,4) if multi else 1))
                if u!=0 and v!=6 and rng.randrange(2):
                    edges.append((v,u))
            rng.shuffle(edges)
            yield "atlas_copies" if multi else "atlas",valid(7,edges)
    for n in (16,48,128):
        for repeat in (1,5):
            rng = Random(9928199+7*n+repeat)
            for _ in range(24):
                yield f"n{n}_max{repeat}",random_graph(n,rng,repeat,8)
