"""Build fresh masked measurement instances separately from controllers and scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recover a way of composing short partial measurements and predict where it will stop
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary measurement search on simulated ports and network topologies
"""
from itertools import combinations
from random import Random

import networkx as nx
from development import circuit
from forge import check,dual,random_case


def network(seed,index,g,pair):
    rng = Random(917333*seed+index)
    n = len(g)
    basis = [1<<j for j in range(n)]
    for _ in range(n*8):
        u,v = rng.sample(range(n),2)
        basis[u] ^= basis[v]
    taps = [basis[u]^basis[v] for u,v in g.edges()]
    rng.shuffle(taps)
    a,b = pair
    return [n,[],dual([basis[a]^basis[b]],n),taps]


def draws(cohort):
    check(cohort in (0,1) and nx.__version__=="3.6.1","Wrong benchmark")
    first = (nx.tutte_graph,nx.truncated_cube_graph,nx.desargues_graph)
    second = (nx.les_miserables_graph,nx.hoffman_singleton_graph,nx.dodecahedral_graph)
    keys = []
    for builder in (first,second)[cohort]:
        graph = nx.convert_node_labels_to_integers(builder())
        pairs = list(combinations(range(len(graph)),2))
        for a,b in Random("cohort-"+builder.__name__).sample(pairs,24):
            keys.append((builder.__name__,(a,b),graph))
    for i in range(24):
        rng = Random(68000577+10011*cohort+i)
        n = rng.randrange(27,45) if not cohort else rng.randrange(52,80)
        count = n+rng.randint(18,27+cohort*20)
        g = nx.Graph()
        for j in range(1,n):
            g.add_edge(j,rng.randrange(j))
        while g.size()<count:
            g.add_edge(*rng.sample(range(n),2))
        keys.append(("generated",tuple(rng.sample(range(n),2)),g))
    for i in range(12):
        keys += [("rank",i,None),("nullity",i,None)]
    for i in range(24):
        keys.append(("bounded",i,None))
    Random(4428829+cohort).shuffle(keys)
    check(len(keys)==144,"Wrong population")
    return keys


def build(cohort,index,task):
    name,key,graph = task
    if graph is not None:
        return network(189+cohort,index,graph,key),None
    seed = 48007009+1000*cohort+index
    if name=="bounded":
        m = 48<<cohort
        return circuit(seed,m,m//2,1+key%5)
    m = (26 if not cohort else 50)+key
    r = 4+key%7 if name=="rank" else m-3-key%9
    return random_case(r,m-r,seed),None
