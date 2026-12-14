"""Mix the evaluation order and coordinates for independent network and random response problems.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer
"""
from itertools import combinations
from random import Random
import networkx as nx

from search import check,dual
from diagnose import random_case


def instances():
    check(nx.__version__=="3.6.1","Graph collection changed")
    tasks = []
    for j,m in enumerate((18,24,30,36,42,48)):
        for i in range(8):
            for k,r in enumerate((i+3,m-i-2)):
                tasks.append(("random",r,m-r,102077+j*100+i*2+k))
    for j,constructor in enumerate((nx.krackhardt_kite_graph,nx.florentine_families_graph,
                                    nx.karate_club_graph,nx.davis_southern_women_graph)):
        g = nx.convert_node_labels_to_integers(constructor())
        pairs = list(combinations(range(len(g)),2))
        if j>=2:
            pairs = Random(71033+j).sample(pairs,64)
        for u,v in pairs:
            tasks.append((constructor.__name__,u,v,g))
    Random(911033).shuffle(tasks)
    return tasks


def system(i,task):
    name,a,b,obj = task
    if name=="random":
        return random_case(a,b,obj)
    rng = Random(57621+i)
    n = len(obj)
    basis = [1<<j for j in range(n)]
    for _ in range(n*8):
        u,v = rng.sample(range(n),2)
        basis[u] ^= basis[v]
    taps = [basis[u]^basis[v] for u,v in obj.edges()]
    rng.shuffle(taps)
    return [n,[],dual([basis[a]^basis[b]],n),taps]
